#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <hdf5.h>

namespace hdf5 {

enum class ElementType {
    Int8,
    UInt8,
    Int16,
    UInt16,
    Int32,
    UInt32,
    Int64,
    UInt64,
    Float32,
    Float64,
    Unknown,
};

struct VariableInfo {
    std::string name;
    std::string matlabClass;
    std::vector<hsize_t> dimensions;
    bool isComplex = false;
    bool isEmpty = false;
    bool isDataset = false;
};

struct NumericArray {
    std::vector<hsize_t> dimensions;
    ElementType elementType = ElementType::Unknown;
    std::vector<std::uint8_t> rawData;

    std::size_t elementCount() const;

    template <typename T>
    const T* data() const {
        if (rawData.empty()) {
            return nullptr;
        }
        return reinterpret_cast<const T*>(rawData.data());
    }
};

enum class MatValueKind {
    Empty,
    Numeric,
    String,
    Logical,
    Cell,
    Struct,
    Unsupported,
};

struct MatValue {
    MatValueKind kind = MatValueKind::Empty;
    std::string matlabClass;
    std::vector<hsize_t> dimensions;

    NumericArray numeric;
    std::string stringValue;
    std::vector<std::shared_ptr<MatValue>> cellElements;

    std::vector<std::string> structFieldNames;
    std::vector<std::vector<std::shared_ptr<MatValue>>> structFieldValues;
};

class Mat73Reader {
public:
    explicit Mat73Reader(const std::string& path);
    ~Mat73Reader();

    Mat73Reader(const Mat73Reader&) = delete;
    Mat73Reader& operator=(const Mat73Reader&) = delete;

    Mat73Reader(Mat73Reader&& other) noexcept;
    Mat73Reader& operator=(Mat73Reader&& other) noexcept;

    std::vector<VariableInfo> listVariables() const;
    NumericArray readNumericArray(const std::string& name) const;
    std::vector<double> readAsDouble(const std::string& name) const;
    std::string readString(const std::string& name) const;
    MatValue readValue(const std::string& name) const;

private:
    hid_t file_ = H5I_INVALID_HID;
};

}  // namespace hdf5
