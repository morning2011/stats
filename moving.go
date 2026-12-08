package stats

// MovingMedian calculates the rolling median of the input over a trailing
// window. Only fully-populated windows produce output, so the result has
// len(input)-window+1 entries and entry i is the median of input[i : i+window].
// The window must satisfy 1 <= window <= len(input) or ErrBounds is
// returned. An empty input returns ErrEmptyInput.
func MovingMedian(input Float64Data, window int) ([]float64, error) {

	if input.Len() == 0 {
		return nil, ErrEmptyInput
	}

	if window < 1 || window > input.Len() {
		return nil, ErrBounds
	}

	// A one-element window is exactly the input element for every
	// statistic; returning a fresh copy also preserves the documented
	// copy-on-return semantics (callers may mutate the result).
	if window == 1 {
		out := make([]float64, input.Len())
		copy(out, input)
		return out, nil
	}

	return rollingMedian(input, window), nil
}

// MovingMin calculates the rolling minimum of the input over a trailing
// window. Only fully-populated windows produce output, so the result has
// len(input)-window+1 entries and entry i is the minimum of
// input[i : i+window]. The window must satisfy 1 <= window <= len(input) or
// ErrBounds is returned. An empty input returns ErrEmptyInput.
func MovingMin(input Float64Data, window int) ([]float64, error) {

	if input.Len() == 0 {
		return nil, ErrEmptyInput
	}

	if window < 1 || window > input.Len() {
		return nil, ErrBounds
	}

	if window == 1 {
		out := make([]float64, input.Len())
		copy(out, input)
		return out, nil
	}

	return rollingMinMax(input, window, true), nil
}

// MovingMax calculates the rolling maximum of the input over a trailing
// window. Only fully-populated windows produce output, so the result has
// len(input)-window+1 entries and entry i is the maximum of
// input[i : i+window]. The window must satisfy 1 <= window <= len(input) or
// ErrBounds is returned. An empty input returns ErrEmptyInput.
func MovingMax(input Float64Data, window int) ([]float64, error) {

	if input.Len() == 0 {
		return nil, ErrEmptyInput
	}

	if window < 1 || window > input.Len() {
		return nil, ErrBounds
	}

	if window == 1 {
		out := make([]float64, input.Len())
		copy(out, input)
		return out, nil
	}

	return rollingMinMax(input, window, false), nil
}

// MovingSum calculates the rolling sum of the input over a trailing
// window. Only fully-populated windows produce output, so the result has
// len(input)-window+1 entries and entry i is the sum of input[i : i+window].
// The window must satisfy 1 <= window <= len(input) or ErrBounds is
// returned. An empty input returns ErrEmptyInput.
func MovingSum(input Float64Data, window int) ([]float64, error) {

	if input.Len() == 0 {
		return nil, ErrEmptyInput
	}

	if window < 1 || window > input.Len() {
		return nil, ErrBounds
	}

	if window == 1 {
		out := make([]float64, input.Len())
		copy(out, input)
		return out, nil
	}

	return rollingSum(input, window), nil
}

// MovingMedian returns the rolling median of the data over a trailing window
func (f Float64Data) MovingMedian(window int) ([]float64, error) {
	return MovingMedian(f, window)
}

// MovingMin returns the rolling minimum of the data over a trailing window
func (f Float64Data) MovingMin(window int) ([]float64, error) {
	return MovingMin(f, window)
}

// MovingMax returns the rolling maximum of the data over a trailing window
func (f Float64Data) MovingMax(window int) ([]float64, error) {
	return MovingMax(f, window)
}

// MovingSum returns the rolling sum of the data over a trailing window
func (f Float64Data) MovingSum(window int) ([]float64, error) {
	return MovingSum(f, window)
}
