#ifndef NNET_SLICE_STREAM_H_
#define NNET_SLICE_STREAM_H_

namespace nnet {

// Channel (last-dim) slicing: for each beat select channels [slice_start, slice_end)
// data_T carries n_chan elements; res_T carries slice_size elements
template <class data_T, class res_T, typename CONFIG_T>
void slice_chan(hls::stream<data_T> &data, hls::stream<res_T> &res) {
#pragma HLS PIPELINE
    for (int i = 0; i < CONFIG_T::n_outer; i++) {
        data_T beat = data.read();
        res_T out;
        for (int c = 0; c < CONFIG_T::slice_size; c++) {
#pragma HLS UNROLL
            out[c] = beat[CONFIG_T::slice_start + c];
        }
        res.write(out);
    }
}

// Height-axis slicing: discard rows outside [slice_start, slice_end)
// Each row is in_width beats; each beat carries n_chan channels
template <class data_T, class res_T, typename CONFIG_T>
void slice_height(hls::stream<data_T> &data, hls::stream<res_T> &res) {
#pragma HLS PIPELINE
    for (int i = 0; i < CONFIG_T::slice_start; i++) {
        for (int j = 0; j < CONFIG_T::in_width; j++) {
            data.read();
        }
    }
    for (int i = 0; i < CONFIG_T::slice_size; i++) {
        for (int j = 0; j < CONFIG_T::in_width; j++) {
            res.write(data.read());
        }
    }
    for (int i = CONFIG_T::slice_end; i < CONFIG_T::in_height; i++) {
        for (int j = 0; j < CONFIG_T::in_width; j++) {
            data.read();
        }
    }
}

// Width-axis slicing: for each row discard columns outside [slice_start, slice_end)
// in_height rows; each column is one beat carrying n_chan channels
template <class data_T, class res_T, typename CONFIG_T>
void slice_width(hls::stream<data_T> &data, hls::stream<res_T> &res) {
#pragma HLS PIPELINE
    for (int i = 0; i < CONFIG_T::in_height; i++) {
        for (int j = 0; j < CONFIG_T::slice_start; j++) {
            data.read();
        }
        for (int j = 0; j < CONFIG_T::slice_size; j++) {
            res.write(data.read());
        }
        for (int j = CONFIG_T::slice_end; j < CONFIG_T::in_width; j++) {
            data.read();
        }
    }
}

} // namespace nnet

#endif
