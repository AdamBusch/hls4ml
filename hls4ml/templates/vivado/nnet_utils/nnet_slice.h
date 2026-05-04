#ifndef NNET_SLICE_H_
#define NNET_SLICE_H_

namespace nnet {

struct slice_config {
    static const unsigned n_chan = 1;
    static const unsigned n_outer = 1;
    static const unsigned in_height = 1;
    static const unsigned in_width = 1;
    static const unsigned slice_axis = 0;
    static const unsigned slice_start = 0;
    static const unsigned slice_end = 1;
    static const unsigned slice_size = 1;
};

// Channel (last-dim) slicing: for each spatial element, select channels [slice_start, slice_end)
// Input layout: [n_outer, n_chan] flattened; output: [n_outer, slice_size] flattened
template <class data_T, class res_T, typename CONFIG_T>
void slice_chan(data_T data[CONFIG_T::n_outer * CONFIG_T::n_chan],
                res_T res[CONFIG_T::n_outer * CONFIG_T::slice_size]) {
#pragma HLS PIPELINE
    for (int i = 0; i < CONFIG_T::n_outer; i++) {
        for (int c = 0; c < CONFIG_T::slice_size; c++) {
            res[i * CONFIG_T::slice_size + c] = data[i * CONFIG_T::n_chan + CONFIG_T::slice_start + c];
        }
    }
}

// Height-axis slicing: select rows [slice_start, slice_end) from [in_height, in_width, n_chan]
template <class data_T, class res_T, typename CONFIG_T>
void slice_height(data_T data[CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_chan],
                  res_T res[CONFIG_T::slice_size * CONFIG_T::in_width * CONFIG_T::n_chan]) {
#pragma HLS PIPELINE
    for (int i = 0; i < CONFIG_T::slice_size; i++) {
        for (int j = 0; j < CONFIG_T::in_width * CONFIG_T::n_chan; j++) {
            res[i * CONFIG_T::in_width * CONFIG_T::n_chan + j] =
                data[(i + CONFIG_T::slice_start) * CONFIG_T::in_width * CONFIG_T::n_chan + j];
        }
    }
}

// Width-axis slicing: select columns [slice_start, slice_end) from each row
// Works for 2-D [in_width, n_chan] (in_height=1) and 3-D [in_height, in_width, n_chan]
template <class data_T, class res_T, typename CONFIG_T>
void slice_width(data_T data[CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_chan],
                 res_T res[CONFIG_T::in_height * CONFIG_T::slice_size * CONFIG_T::n_chan]) {
#pragma HLS PIPELINE
    for (int i = 0; i < CONFIG_T::in_height; i++) {
        for (int j = 0; j < CONFIG_T::slice_size; j++) {
            for (int c = 0; c < CONFIG_T::n_chan; c++) {
                res[(i * CONFIG_T::slice_size + j) * CONFIG_T::n_chan + c] =
                    data[(i * CONFIG_T::in_width + CONFIG_T::slice_start + j) * CONFIG_T::n_chan + c];
            }
        }
    }
}

} // namespace nnet

#endif
