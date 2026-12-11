#pragma once

// TensorRT >= 10.13 removed SampleUniquePtr/InferDeleter from the sample
// common headers. The MURAL plugin was written against the older samples, so
// provide the same helpers here.
#include <memory>

namespace samplesCommon
{
struct InferDeleter
{
    template <typename T>
    void operator()(T* obj) const
    {
        delete obj;
    }
};

template <typename T>
using SampleUniquePtr = std::unique_ptr<T, InferDeleter>;
} // namespace samplesCommon
