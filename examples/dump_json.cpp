#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "hdf5/mat73_reader.h"

namespace {

void writeIndent(std::ostream& os, int depth) {
    for (int i = 0; i < depth; ++i) {
        os << "  ";
    }
}

std::string escapeJson(const std::string& in) {
    std::string out;
    out.reserve(in.size() + 8);

    for (char c : in) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[7]{};
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned char>(c));
                    out += buf;
                } else {
                    out.push_back(c);
                }
                break;
        }
    }

    return out;
}

const char* kindName(hdf5::MatValueKind kind) {
    switch (kind) {
        case hdf5::MatValueKind::Empty: return "empty";
        case hdf5::MatValueKind::Numeric: return "numeric";
        case hdf5::MatValueKind::String: return "string";
        case hdf5::MatValueKind::Logical: return "logical";
        case hdf5::MatValueKind::Cell: return "cell";
        case hdf5::MatValueKind::Struct: return "struct";
        case hdf5::MatValueKind::Unsupported: return "unsupported";
    }
    return "unknown";
}

void writeJsonString(std::ostream& os, const std::string& s) {
    os << '"' << escapeJson(s) << '"';
}

void writeDims(std::ostream& os, const std::vector<hsize_t>& dims) {
    os << '[';
    for (std::size_t i = 0; i < dims.size(); ++i) {
        if (i > 0) {
            os << ',';
        }
        os << dims[i];
    }
    os << ']';
}

template <typename T>
void writeNumberVector(std::ostream& os, const T* data, std::size_t count) {
    os << '[';
    for (std::size_t i = 0; i < count; ++i) {
        if (i > 0) {
            os << ',';
        }
        os << data[i];
    }
    os << ']';
}

void writeNumericData(std::ostream& os, const hdf5::NumericArray& numeric, bool logicalMode) {
    const std::size_t count = numeric.elementCount();

    if (logicalMode) {
        os << '[';
        const auto* p = numeric.data<std::uint8_t>();
        for (std::size_t i = 0; i < count; ++i) {
            if (i > 0) {
                os << ',';
            }
            os << ((p != nullptr && p[i] != 0) ? "true" : "false");
        }
        os << ']';
        return;
    }

    switch (numeric.elementType) {
        case hdf5::ElementType::Int8:
            writeNumberVector(os, numeric.data<std::int8_t>(), count);
            break;
        case hdf5::ElementType::UInt8:
            writeNumberVector(os, numeric.data<std::uint8_t>(), count);
            break;
        case hdf5::ElementType::Int16:
            writeNumberVector(os, numeric.data<std::int16_t>(), count);
            break;
        case hdf5::ElementType::UInt16:
            writeNumberVector(os, numeric.data<std::uint16_t>(), count);
            break;
        case hdf5::ElementType::Int32:
            writeNumberVector(os, numeric.data<std::int32_t>(), count);
            break;
        case hdf5::ElementType::UInt32:
            writeNumberVector(os, numeric.data<std::uint32_t>(), count);
            break;
        case hdf5::ElementType::Int64:
            writeNumberVector(os, numeric.data<std::int64_t>(), count);
            break;
        case hdf5::ElementType::UInt64:
            writeNumberVector(os, numeric.data<std::uint64_t>(), count);
            break;
        case hdf5::ElementType::Float32:
            writeNumberVector(os, numeric.data<float>(), count);
            break;
        case hdf5::ElementType::Float64:
            writeNumberVector(os, numeric.data<double>(), count);
            break;
        case hdf5::ElementType::Unknown:
            os << "null";
            break;
    }
}

void writeValue(std::ostream& os, const hdf5::MatValue& value, int depth) {
    os << "{\n";

    writeIndent(os, depth + 1);
    os << "\"kind\":";
    writeJsonString(os, kindName(value.kind));
    os << ",\n";

    writeIndent(os, depth + 1);
    os << "\"matlabClass\":";
    writeJsonString(os, value.matlabClass);
    os << ",\n";

    writeIndent(os, depth + 1);
    os << "\"dimensions\":";
    writeDims(os, value.dimensions);

    if (value.kind == hdf5::MatValueKind::String) {
        os << ",\n";
        writeIndent(os, depth + 1);
        os << "\"value\":";
        writeJsonString(os, value.stringValue);
    } else if (value.kind == hdf5::MatValueKind::Numeric || value.kind == hdf5::MatValueKind::Logical) {
        os << ",\n";
        writeIndent(os, depth + 1);
        os << "\"data\":";
        writeNumericData(os, value.numeric, value.kind == hdf5::MatValueKind::Logical);
    } else if (value.kind == hdf5::MatValueKind::Cell) {
        os << ",\n";
        writeIndent(os, depth + 1);
        os << "\"elements\":[";
        if (!value.cellElements.empty()) {
            os << "\n";
        }
        for (std::size_t i = 0; i < value.cellElements.size(); ++i) {
            writeIndent(os, depth + 2);
            if (value.cellElements[i]) {
                writeValue(os, *value.cellElements[i], depth + 2);
            } else {
                os << "null";
            }
            if (i + 1 < value.cellElements.size()) {
                os << ',';
            }
            os << '\n';
        }
        if (!value.cellElements.empty()) {
            writeIndent(os, depth + 1);
        }
        os << ']';
    } else if (value.kind == hdf5::MatValueKind::Struct) {
        os << ",\n";
        writeIndent(os, depth + 1);
        os << "\"fields\":{\n";

        for (std::size_t f = 0; f < value.structFieldNames.size(); ++f) {
            writeIndent(os, depth + 2);
            writeJsonString(os, value.structFieldNames[f]);
            os << ":[";

            const auto& fieldValues = value.structFieldValues[f];
            if (!fieldValues.empty()) {
                os << '\n';
            }

            for (std::size_t i = 0; i < fieldValues.size(); ++i) {
                writeIndent(os, depth + 3);
                if (fieldValues[i]) {
                    writeValue(os, *fieldValues[i], depth + 3);
                } else {
                    os << "null";
                }
                if (i + 1 < fieldValues.size()) {
                    os << ',';
                }
                os << '\n';
            }

            if (!fieldValues.empty()) {
                writeIndent(os, depth + 2);
            }
            os << ']';

            if (f + 1 < value.structFieldNames.size()) {
                os << ',';
            }
            os << '\n';
        }

        writeIndent(os, depth + 1);
        os << '}';
    }

    os << '\n';
    writeIndent(os, depth);
    os << '}';
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: hdf5_dump_json <path-to-file.mat> <variable-name>\n";
        return 1;
    }

    try {
        hdf5::Mat73Reader reader(argv[1]);
        const auto value = reader.readValue(argv[2]);
        writeValue(std::cout, value, 0);
        std::cout << '\n';
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << '\n';
        return 2;
    }

    return 0;
}