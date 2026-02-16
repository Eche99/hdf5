#include "hdf5/mat73_reader.h"

#include <algorithm>
#include <cstring>
#include <limits>

namespace hdf5 {
namespace {

struct H5Handle {
    hid_t id = H5I_INVALID_HID;
    herr_t (*closeFn)(hid_t) = nullptr;

    H5Handle() = default;
    H5Handle(hid_t value, herr_t (*closer)(hid_t)) : id(value), closeFn(closer) {}

    ~H5Handle() {
        if (id >= 0 && closeFn != nullptr) {
            closeFn(id);
        }
    }

    H5Handle(const H5Handle&) = delete;
    H5Handle& operator=(const H5Handle&) = delete;

    H5Handle(H5Handle&& other) noexcept : id(other.id), closeFn(other.closeFn) {
        other.id = H5I_INVALID_HID;
        other.closeFn = nullptr;
    }

    H5Handle& operator=(H5Handle&& other) noexcept {
        if (this != &other) {
            if (id >= 0 && closeFn != nullptr) {
                closeFn(id);
            }
            id = other.id;
            closeFn = other.closeFn;
            other.id = H5I_INVALID_HID;
            other.closeFn = nullptr;
        }
        return *this;
    }

    explicit operator bool() const { return id >= 0; }
};

std::size_t safeElementCount(const std::vector<hsize_t>& dims) {
    if (dims.empty()) {
        return 1;
    }

    std::size_t count = 1;
    for (hsize_t d : dims) {
        if (d == 0) {
            return 0;
        }
        if (count > std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(d)) {
            throw std::runtime_error("Dataset too large");
        }
        count *= static_cast<std::size_t>(d);
    }
    return count;
}

std::string utf16ToUtf8(const std::vector<std::uint16_t>& data) {
    std::string out;
    out.reserve(data.size());

    for (std::uint16_t code : data) {
        if (code == 0) {
            continue;
        }

        if (code <= 0x7F) {
            out.push_back(static_cast<char>(code));
        } else if (code <= 0x7FF) {
            out.push_back(static_cast<char>(0xC0 | ((code >> 6) & 0x1F)));
            out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xE0 | ((code >> 12) & 0x0F)));
            out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
        }
    }

    return out;
}

std::string readStringAttribute(hid_t objectId, const char* attributeName) {
    if (H5Aexists(objectId, attributeName) <= 0) {
        return {};
    }

    H5Handle attr(H5Aopen(objectId, attributeName, H5P_DEFAULT), H5Aclose);
    if (!attr) {
        return {};
    }

    H5Handle type(H5Aget_type(attr.id), H5Tclose);
    H5Handle space(H5Aget_space(attr.id), H5Sclose);
    if (!type || !space) {
        return {};
    }

    if (H5Tis_variable_str(type.id) > 0) {
        char* value = nullptr;
        if (H5Aread(attr.id, type.id, &value) < 0) {
            return {};
        }
        std::string out = value != nullptr ? value : "";
        H5free_memory(value);
        return out;
    }

    const std::size_t size = static_cast<std::size_t>(H5Tget_size(type.id));
    if (size == 0) {
        return {};
    }

    std::vector<char> buffer(size + 1, '\0');
    if (H5Aread(attr.id, type.id, buffer.data()) < 0) {
        return {};
    }

    return std::string(buffer.data());
}

std::vector<hsize_t> readDatasetDimensions(hid_t datasetId) {
    H5Handle space(H5Dget_space(datasetId), H5Sclose);
    if (!space) {
        throw std::runtime_error("Failed to read dataset dataspace");
    }

    const int rank = H5Sget_simple_extent_ndims(space.id);
    if (rank < 0) {
        throw std::runtime_error("Failed to read dataset rank");
    }

    std::vector<hsize_t> dims(static_cast<std::size_t>(rank));
    if (rank > 0 && H5Sget_simple_extent_dims(space.id, dims.data(), nullptr) < 0) {
        throw std::runtime_error("Failed to read dataset dimensions");
    }
    return dims;
}

ElementType mapType(hid_t datasetType) {
    const H5T_class_t cls = H5Tget_class(datasetType);
    const std::size_t size = static_cast<std::size_t>(H5Tget_size(datasetType));

    if (cls == H5T_FLOAT) {
        if (size == 4) return ElementType::Float32;
        if (size == 8) return ElementType::Float64;
        return ElementType::Unknown;
    }

    if (cls == H5T_INTEGER) {
        const H5T_sign_t sign = H5Tget_sign(datasetType);
        if (sign == H5T_SGN_NONE) {
            if (size == 1) return ElementType::UInt8;
            if (size == 2) return ElementType::UInt16;
            if (size == 4) return ElementType::UInt32;
            if (size == 8) return ElementType::UInt64;
            return ElementType::Unknown;
        }

        if (size == 1) return ElementType::Int8;
        if (size == 2) return ElementType::Int16;
        if (size == 4) return ElementType::Int32;
        if (size == 8) return ElementType::Int64;
    }

    return ElementType::Unknown;
}

bool isObjectReferenceDataset(hid_t datasetType) {
    return H5Tget_class(datasetType) == H5T_REFERENCE && H5Tequal(datasetType, H5T_STD_REF_OBJ) > 0;
}

bool isNullRef(const hobj_ref_t& ref) {
    static const hobj_ref_t zero{};
    return std::memcmp(&ref, &zero, sizeof(hobj_ref_t)) == 0;
}

NumericArray readNumericDatasetFromId(hid_t datasetId) {
    H5Handle type(H5Dget_type(datasetId), H5Tclose);
    if (!type) {
        throw std::runtime_error("Failed to read dataset type");
    }

    const H5T_class_t cls = H5Tget_class(type.id);
    if (cls != H5T_INTEGER && cls != H5T_FLOAT) {
        throw std::runtime_error("Dataset is not numeric");
    }

    NumericArray out;
    out.dimensions = readDatasetDimensions(datasetId);
    out.elementType = mapType(type.id);

    const std::size_t elemCount = out.elementCount();
    const std::size_t elemSize = static_cast<std::size_t>(H5Tget_size(type.id));

    if (elemCount > 0) {
        out.rawData.resize(elemCount * elemSize);
        if (H5Dread(datasetId, type.id, H5S_ALL, H5S_ALL, H5P_DEFAULT, out.rawData.data()) < 0) {
            throw std::runtime_error("Failed reading numeric dataset data");
        }
    }

    return out;
}

std::string readStringDatasetFromId(hid_t datasetId) {
    H5Handle type(H5Dget_type(datasetId), H5Tclose);
    if (!type) {
        throw std::runtime_error("Failed to read dataset type");
    }

    const auto dims = readDatasetDimensions(datasetId);
    const std::size_t count = safeElementCount(dims);

    if (H5Tget_class(type.id) != H5T_INTEGER) {
        throw std::runtime_error("String dataset must be integer encoded");
    }

    if (H5Tget_size(type.id) == 1) {
        std::string out(count, '\0');
        if (count > 0 && H5Dread(datasetId, type.id, H5S_ALL, H5S_ALL, H5P_DEFAULT, out.data()) < 0) {
            throw std::runtime_error("Failed reading byte string dataset");
        }
        out.erase(std::find(out.begin(), out.end(), '\0'), out.end());
        return out;
    }

    if (H5Tget_size(type.id) == 2 && H5Tget_sign(type.id) == H5T_SGN_NONE) {
        std::vector<std::uint16_t> buffer(count);
        if (count > 0 && H5Dread(datasetId, type.id, H5S_ALL, H5S_ALL, H5P_DEFAULT, buffer.data()) < 0) {
            throw std::runtime_error("Failed reading UTF-16 char dataset");
        }
        return utf16ToUtf8(buffer);
    }

    throw std::runtime_error("Unsupported string encoding");
}

std::shared_ptr<MatValue> decodeObject(hid_t objectId);

std::vector<hobj_ref_t> readReferenceDataset(hid_t datasetId, std::vector<hsize_t>* dimsOut) {
    H5Handle type(H5Dget_type(datasetId), H5Tclose);
    if (!type || !isObjectReferenceDataset(type.id)) {
        throw std::runtime_error("Dataset is not an object reference array");
    }

    const auto dims = readDatasetDimensions(datasetId);
    const std::size_t count = safeElementCount(dims);

    std::vector<hobj_ref_t> refs(count);
    if (count > 0 && H5Dread(datasetId, H5T_STD_REF_OBJ, H5S_ALL, H5S_ALL, H5P_DEFAULT, refs.data()) < 0) {
        throw std::runtime_error("Failed reading object reference dataset");
    }

    if (dimsOut != nullptr) {
        *dimsOut = dims;
    }
    return refs;
}

std::shared_ptr<MatValue> decodeReference(hid_t anchorObjectId, const hobj_ref_t& ref) {
    auto out = std::make_shared<MatValue>();
    if (isNullRef(ref)) {
        out->kind = MatValueKind::Empty;
        return out;
    }

    H5Handle referenced(H5Rdereference2(anchorObjectId, H5P_DEFAULT, H5R_OBJECT, &ref), H5Oclose);
    if (!referenced) {
        throw std::runtime_error("Failed to dereference MAT object reference");
    }

    return decodeObject(referenced.id);
}

std::shared_ptr<MatValue> decodeStructGroup(hid_t groupId) {
    auto out = std::make_shared<MatValue>();
    out->kind = MatValueKind::Struct;
    out->matlabClass = "struct";
    out->dimensions = {1, 1};

    hsize_t idx = 0;
    auto callback = [](hid_t gid, const char* name, const H5L_info_t*, void* opData) -> herr_t {
        auto* v = static_cast<MatValue*>(opData);
        if (v == nullptr) {
            return -1;
        }

        if (std::strcmp(name, "#refs#") == 0) {
            return 0;
        }

        H5Handle fieldObject(H5Oopen(gid, name, H5P_DEFAULT), H5Oclose);
        if (!fieldObject) {
            return 0;
        }

        H5O_info_t fieldInfo{};
        if (H5Oget_info(fieldObject.id, &fieldInfo) < 0) {
            return 0;
        }

        std::vector<std::shared_ptr<MatValue>> values;

        if (fieldInfo.type == H5O_TYPE_DATASET) {
            H5Handle fieldType(H5Dget_type(fieldObject.id), H5Tclose);
            if (fieldType && isObjectReferenceDataset(fieldType.id)) {
                std::vector<hsize_t> dims;
                std::vector<hobj_ref_t> refs;
                try {
                    refs = readReferenceDataset(fieldObject.id, &dims);
                } catch (...) {
                    refs.clear();
                }

                if (!dims.empty()) {
                    v->dimensions = dims;
                }

                values.reserve(refs.size());
                for (const auto& ref : refs) {
                    values.push_back(decodeReference(fieldObject.id, ref));
                }
            } else {
                values.push_back(decodeObject(fieldObject.id));
            }
        } else {
            values.push_back(decodeObject(fieldObject.id));
        }

        if (!values.empty()) {
            v->structFieldNames.push_back(name);
            v->structFieldValues.push_back(std::move(values));
        }
        return 0;
    };

    if (H5Literate(groupId, H5_INDEX_NAME, H5_ITER_NATIVE, &idx, callback, out.get()) < 0) {
        throw std::runtime_error("Failed to iterate struct fields");
    }

    return out;
}

std::shared_ptr<MatValue> decodeDataset(hid_t datasetId) {
    auto out = std::make_shared<MatValue>();
    out->matlabClass = readStringAttribute(datasetId, "MATLAB_class");
    out->dimensions = readDatasetDimensions(datasetId);

    H5Handle type(H5Dget_type(datasetId), H5Tclose);
    if (!type) {
        throw std::runtime_error("Failed to read dataset type");
    }

    const std::string cls = out->matlabClass;

    if (cls == "char") {
        out->kind = MatValueKind::String;
        out->stringValue = readStringDatasetFromId(datasetId);
        return out;
    }

    if (cls == "cell") {
        out->kind = MatValueKind::Cell;
        auto refs = readReferenceDataset(datasetId, nullptr);
        out->cellElements.reserve(refs.size());
        for (const auto& ref : refs) {
            out->cellElements.push_back(decodeReference(datasetId, ref));
        }
        return out;
    }

    if (cls == "logical") {
        out->kind = MatValueKind::Logical;
        out->numeric = readNumericDatasetFromId(datasetId);
        return out;
    }

    if (isObjectReferenceDataset(type.id)) {
        out->kind = MatValueKind::Cell;
        auto refs = readReferenceDataset(datasetId, nullptr);
        out->cellElements.reserve(refs.size());
        for (const auto& ref : refs) {
            out->cellElements.push_back(decodeReference(datasetId, ref));
        }
        return out;
    }

    const H5T_class_t typeClass = H5Tget_class(type.id);
    if (typeClass == H5T_FLOAT || typeClass == H5T_INTEGER) {
        out->kind = MatValueKind::Numeric;
        out->numeric = readNumericDatasetFromId(datasetId);
        return out;
    }

    out->kind = MatValueKind::Unsupported;
    return out;
}

std::shared_ptr<MatValue> decodeGroup(hid_t groupId) {
    const std::string cls = readStringAttribute(groupId, "MATLAB_class");
    if (cls == "struct") {
        return decodeStructGroup(groupId);
    }

    auto out = std::make_shared<MatValue>();
    out->kind = MatValueKind::Unsupported;
    out->matlabClass = cls;
    return out;
}

std::shared_ptr<MatValue> decodeObject(hid_t objectId) {
    H5O_info_t info{};
    if (H5Oget_info(objectId, &info) < 0) {
        throw std::runtime_error("Failed to inspect referenced object");
    }

    if (info.type == H5O_TYPE_DATASET) {
        return decodeDataset(objectId);
    }

    if (info.type == H5O_TYPE_GROUP) {
        return decodeGroup(objectId);
    }

    auto out = std::make_shared<MatValue>();
    out->kind = MatValueKind::Unsupported;
    return out;
}

struct ListContext {
    std::vector<VariableInfo>* out = nullptr;
};

herr_t listCallback(hid_t groupId, const char* name, const H5L_info_t*, void* opData) {
    auto* ctx = static_cast<ListContext*>(opData);
    if (ctx == nullptr || ctx->out == nullptr) {
        return -1;
    }

    if (std::strcmp(name, "#refs#") == 0) {
        return 0;
    }

    H5O_info_t objInfo{};
    if (H5Oget_info_by_name(groupId, name, &objInfo, H5P_DEFAULT) < 0) {
        return 0;
    }

    H5Handle object(H5Oopen(groupId, name, H5P_DEFAULT), H5Oclose);
    if (!object) {
        return 0;
    }

    VariableInfo info;
    info.name = name;
    info.matlabClass = readStringAttribute(object.id, "MATLAB_class");
    info.isComplex = readStringAttribute(object.id, "MATLAB_complex") == "1";
    info.isEmpty = readStringAttribute(object.id, "MATLAB_empty") == "1";
    info.isDataset = (objInfo.type == H5O_TYPE_DATASET);

    if (objInfo.type == H5O_TYPE_DATASET) {
        H5Handle ds(H5Dopen2(groupId, name, H5P_DEFAULT), H5Dclose);
        if (ds) {
            info.dimensions = readDatasetDimensions(ds.id);
        }
    }

    ctx->out->push_back(std::move(info));
    return 0;
}

}  // namespace

std::size_t NumericArray::elementCount() const {
    return safeElementCount(dimensions);
}

Mat73Reader::Mat73Reader(const std::string& path) {
    file_ = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if (file_ < 0) {
        throw std::runtime_error("Failed to open MAT v7.3 file: " + path);
    }
}

Mat73Reader::~Mat73Reader() {
    if (file_ >= 0) {
        H5Fclose(file_);
    }
}

Mat73Reader::Mat73Reader(Mat73Reader&& other) noexcept : file_(other.file_) {
    other.file_ = H5I_INVALID_HID;
}

Mat73Reader& Mat73Reader::operator=(Mat73Reader&& other) noexcept {
    if (this != &other) {
        if (file_ >= 0) {
            H5Fclose(file_);
        }
        file_ = other.file_;
        other.file_ = H5I_INVALID_HID;
    }
    return *this;
}

std::vector<VariableInfo> Mat73Reader::listVariables() const {
    if (file_ < 0) {
        throw std::runtime_error("File handle is not valid");
    }

    std::vector<VariableInfo> vars;
    ListContext ctx{&vars};

    hsize_t index = 0;
    if (H5Literate(file_, H5_INDEX_NAME, H5_ITER_NATIVE, &index, &listCallback, &ctx) < 0) {
        throw std::runtime_error("Failed to iterate MAT file root");
    }

    std::sort(vars.begin(), vars.end(), [](const VariableInfo& a, const VariableInfo& b) {
        return a.name < b.name;
    });

    return vars;
}

NumericArray Mat73Reader::readNumericArray(const std::string& name) const {
    if (file_ < 0) {
        throw std::runtime_error("File handle is not valid");
    }

    H5Handle ds(H5Dopen2(file_, name.c_str(), H5P_DEFAULT), H5Dclose);
    if (!ds) {
        throw std::runtime_error("Variable not found as dataset: " + name);
    }

    return readNumericDatasetFromId(ds.id);
}

std::vector<double> Mat73Reader::readAsDouble(const std::string& name) const {
    NumericArray in = readNumericArray(name);
    const std::size_t count = in.elementCount();
    std::vector<double> out(count);

    switch (in.elementType) {
        case ElementType::Int8: {
            auto* p = in.data<std::int8_t>();
            std::transform(p, p + count, out.begin(), [](std::int8_t v) { return static_cast<double>(v); });
            break;
        }
        case ElementType::UInt8: {
            auto* p = in.data<std::uint8_t>();
            std::transform(p, p + count, out.begin(), [](std::uint8_t v) { return static_cast<double>(v); });
            break;
        }
        case ElementType::Int16: {
            auto* p = in.data<std::int16_t>();
            std::transform(p, p + count, out.begin(), [](std::int16_t v) { return static_cast<double>(v); });
            break;
        }
        case ElementType::UInt16: {
            auto* p = in.data<std::uint16_t>();
            std::transform(p, p + count, out.begin(), [](std::uint16_t v) { return static_cast<double>(v); });
            break;
        }
        case ElementType::Int32: {
            auto* p = in.data<std::int32_t>();
            std::transform(p, p + count, out.begin(), [](std::int32_t v) { return static_cast<double>(v); });
            break;
        }
        case ElementType::UInt32: {
            auto* p = in.data<std::uint32_t>();
            std::transform(p, p + count, out.begin(), [](std::uint32_t v) { return static_cast<double>(v); });
            break;
        }
        case ElementType::Int64: {
            auto* p = in.data<std::int64_t>();
            std::transform(p, p + count, out.begin(), [](std::int64_t v) { return static_cast<double>(v); });
            break;
        }
        case ElementType::UInt64: {
            auto* p = in.data<std::uint64_t>();
            std::transform(p, p + count, out.begin(), [](std::uint64_t v) { return static_cast<double>(v); });
            break;
        }
        case ElementType::Float32: {
            auto* p = in.data<float>();
            std::transform(p, p + count, out.begin(), [](float v) { return static_cast<double>(v); });
            break;
        }
        case ElementType::Float64: {
            auto* p = in.data<double>();
            std::copy(p, p + count, out.begin());
            break;
        }
        default:
            throw std::runtime_error("Unsupported numeric type conversion");
    }

    return out;
}

std::string Mat73Reader::readString(const std::string& name) const {
    if (file_ < 0) {
        throw std::runtime_error("File handle is not valid");
    }

    H5Handle ds(H5Dopen2(file_, name.c_str(), H5P_DEFAULT), H5Dclose);
    if (!ds) {
        throw std::runtime_error("Variable not found as dataset: " + name);
    }

    return readStringDatasetFromId(ds.id);
}

MatValue Mat73Reader::readValue(const std::string& name) const {
    if (file_ < 0) {
        throw std::runtime_error("File handle is not valid");
    }

    H5Handle object(H5Oopen(file_, name.c_str(), H5P_DEFAULT), H5Oclose);
    if (!object) {
        throw std::runtime_error("Variable not found: " + name);
    }

    const auto decoded = decodeObject(object.id);
    if (!decoded) {
        throw std::runtime_error("Failed to decode variable: " + name);
    }

    return *decoded;
}

}  // namespace hdf5
