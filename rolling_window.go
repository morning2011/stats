package stats

import (
	"math"
	"sort"
)

// This file contains the linear (or near-linear) engines behind the
// rolling window statistics. The previous implementations recomputed each
// window from scratch (O(len(input)*window)), which at the monitoring scale
// of 200000 points with a 2000-point window took tens of seconds for the
// median and hundreds of milliseconds for sum/min/max.
//
//   - rollingMinMax uses a monotonic deque of indices: every index enters
//     and leaves the deque at most once, so the whole pass is O(n).
//   - rollingSum slides a compensated sum whose update term is the
//     incoming-minus-outgoing difference; a periodic direct rebuild
//     reconciles the accumulator with an independent sequential sum, so
//     neither a large global offset nor transient spikes leave any
//     accumulated drift.
//   - rollingMedian maintains Fenwick-tree counts over coordinate-compressed
//     values, giving each order statistic in O(log n); the whole pass is
//     O(n log n) with a small constant.
//
// All engines assume the window has already been validated
// (1 <= window <= len(input)) and never mutate the input slice.

// sumRebuildEvery is the number of output windows between direct
// recomputations of the sliding sum. The reconciliation costs at most
// window additions per rebuild and bounds any recurrence rounding.
const sumRebuildEvery = 1024

// rollingMinMax returns the sliding minimum (wantMin == true) or maximum
// over trailing windows of the given size. Every window containing a NaN
// yields NaN, matching Min/Max, which return NaN for any NaN in the slice.
// Ties keep the first occurrence inside the window, matching the strict
// comparisons used by Min and Max.
func rollingMinMax(input Float64Data, window int, wantMin bool) []float64 {
	n := len(input)
	outputCount := n - window + 1
	out := make([]float64, outputCount)

	// Deque of indices with strictly monotonic values (non-decreasing for
	// min, non-increasing for max). The slice is used as a ring-free deque:
	// head is the index of the logical front inside the backing array.
	dq := make([]int, 0, n)
	head := 0
	nanCount := 0

	for i := 0; i < n; i++ {
		v := input[i]
		if math.IsNaN(v) {
			nanCount++
		}
		if i >= window {
			if math.IsNaN(input[i-window]) {
				nanCount--
			}
		}

		// Drop indices that have left the trailing window.
		limit := i - window
		for head < len(dq) && dq[head] <= limit {
			head++
		}

		// Enforce the monotonic invariant from the back. A strict
		// comparison (rather than >= / <=) retains equal values and thus
		// preserves the first occurrence of a tie.
		if wantMin {
			for len(dq) > head && input[dq[len(dq)-1]] > v {
				dq = dq[:len(dq)-1]
			}
		} else {
			for len(dq) > head && input[dq[len(dq)-1]] < v {
				dq = dq[:len(dq)-1]
			}
		}
		dq = append(dq, i)

		if i < window-1 {
			continue
		}
		k := i - window + 1
		if nanCount > 0 {
			out[k] = math.NaN()
		} else {
			out[k] = input[dq[head]]
		}
	}

	return out
}

// rollingSum returns the sliding sum over trailing windows. The first
// window is summed in the same left-to-right order as Sum. Each slide adds
// the difference between the incoming and outgoing values (the common
// level of a shifted series cancels in this subtraction) and carries a
// Kahan compensation term. At fixed intervals, and whenever a NaN/Inf
// cancellation has poisoned the accumulator, the current window is summed
// directly, which resets all accumulated rounding and makes that output
// identical to an independent Sum of the window.
func rollingSum(input Float64Data, window int) []float64 {
	n := len(input)
	outputCount := n - window + 1
	out := make([]float64, outputCount)

	var sum, compensation float64
	nanCount := 0
	infCount := 0
	resync := false

	for i := 0; i < n; i++ {
		v := input[i]
		switch {
		case math.IsNaN(v):
			nanCount++
		case math.IsInf(v, 0):
			infCount++
		}

		if i >= window {
			old := input[i-window]
			switch {
			case math.IsNaN(old):
				nanCount--
			case math.IsInf(old, 0):
				infCount--
			}

			// Slide by the endpoint difference with Kahan compensation,
			// exactly as if the difference stream were being summed.
			delta := v - old
			y := delta - compensation
			t := sum + y
			compensation = (t - sum) - y
			sum = t
		} else {
			// Build the initial window with the sequential order of Sum.
			sum += v
		}

		if i < window-1 {
			continue
		}
		k := i - window + 1

		switch {
		case nanCount > 0:
			// A window containing a NaN has a NaN sum under Sum as well.
			out[k] = math.NaN()
			resync = true
		case resync || infCount > 0 ||
			(k > 0 && k%sumRebuildEvery == 0) ||
			math.IsNaN(sum) || math.IsInf(sum, 0):
			// Reconcile with a direct sequential sum of this window. This
			// resets accumulated rounding and mirrors Sum exactly for
			// windows containing Infs or overflowing accumulators.
			sum = 0
			for j := k; j < k+window; j++ {
				sum += input[j]
			}
			compensation = 0
			resync = false
			out[k] = sum
		default:
			out[k] = sum
		}
	}

	return out
}

// medianPair returns the median of the two middle values of an even-sized
// window, replicating Median's final step: Mean of a two-element slice,
// i.e. (lo + hi) / 2 with the same overflow-scaled path as Mean when the
// plain sum would be Inf.
func medianPair(lo, hi float64) float64 {
	s := float64(0) + lo
	s += hi
	if math.IsInf(s, 0) {
		// Mirror Mean's overflow branch for a length-2 input: Frexp(2)
		// gives exponent 2, so scale each value by 2^-2, average the
		// scaled sum by 2, and scale back by 2^2.
		scaled := math.Ldexp(lo, -2) + math.Ldexp(hi, -2)
		return math.Ldexp(scaled/2, 2)
	}
	return s / 2
}

// fenwick is a 1-indexed frequency tree over compressed ranks.
type fenwick struct {
	tree []int
	size int
}

func newFenwick(size int) *fenwick {
	return &fenwick{tree: make([]int, size+1), size: size}
}

// add applies delta to the count at 1-based rank r.
func (f *fenwick) add(r, delta int) {
	for x := r; x <= f.size; x += x & -x {
		f.tree[x] += delta
	}
}

// kth returns the 0-based index into the sorted unique values of the
// k0-th smallest element (k0 is 0-based).
func (f *fenwick) kth(k0 int) int {
	idx := 0
	step := 1
	for step<<1 <= f.size {
		step <<= 1
	}
	for ; step > 0; step >>= 1 {
		next := idx + step
		if next <= f.size && f.tree[next] <= k0 {
			idx = next
			k0 -= f.tree[next]
		}
	}
	return idx
}

// rollingMedian returns the sliding median over trailing windows. Values
// are coordinate-compressed once and a Fenwick tree holds the current
// window's value frequencies, so each median is two order-statistic
// lookups. A window containing NaN produces NaN, as Median does.
func rollingMedian(input Float64Data, window int) []float64 {
	n := len(input)
	outputCount := n - window + 1
	out := make([]float64, outputCount)

	// Sort a private copy to build the compressed alphabet. sort.Float64s
	// places NaNs first; they are excluded from the tree and handled via
	// the sliding NaN count instead.
	sorted := make([]float64, n)
	copy(sorted, input)
	sort.Float64s(sorted)

	uniq := make([]float64, 0, n)
	for _, v := range sorted {
		if math.IsNaN(v) {
			continue
		}
		if len(uniq) == 0 || uniq[len(uniq)-1] != v {
			uniq = append(uniq, v)
		}
	}

	rank := make(map[float64]int, len(uniq))
	for i, v := range uniq {
		rank[v] = i + 1
	}

	fw := newFenwick(len(uniq))
	nanCount := 0

	addValue := func(v float64, delta int) {
		if math.IsNaN(v) {
			return
		}
		fw.add(rank[v], delta)
	}

	// Seed the tree with the first complete window.
	for j := 0; j < window; j++ {
		v := input[j]
		if math.IsNaN(v) {
			nanCount++
		} else {
			addValue(v, 1)
		}
	}

	emit := func(k int) {
		if nanCount > 0 {
			out[k] = math.NaN()
			return
		}
		if window&1 == 1 {
			out[k] = uniq[fw.kth(window/2)]
			return
		}
		lo := uniq[fw.kth(window/2-1)]
		hi := uniq[fw.kth(window/2)]
		out[k] = medianPair(lo, hi)
	}

	emit(0)

	for i := window; i < n; i++ {
		old := input[i-window]
		new := input[i]
		if math.IsNaN(old) {
			nanCount--
		} else {
			addValue(old, -1)
		}
		if math.IsNaN(new) {
			nanCount++
		} else {
			addValue(new, 1)
		}
		emit(i - window + 1)
	}

	return out
}
