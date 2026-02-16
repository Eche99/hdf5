#include <iostream>
#include <string>

#include "hdf5/mat73_reader.h"

namespace {

std::string dimsToString(const std::vector<hsize_t>& dims) {
    if (dims.empty()) {
        return "[]";
    }

    std::string out = "[";
    for (std::size_t i = 0; i < dims.size(); ++i) {
        out += std::to_string(dims[i]);
        if (i + 1 < dims.size()) {
            out += " x ";
        }
    }
    out += "]";
    return out;
}

void indent(int depth) {
    for (int i = 0; i < depth; ++i) {
        std::cout << "  ";
    }
}

void printValue(const hdf5::MatValue& value, int depth) {
    indent(depth);
    std::cout << "class=" << (value.matlabClass.empty() ? "<none>" : value.matlabClass)
              << " dims=" << dimsToString(value.dimensions) << " ";

    switch (value.kind) {
        case hdf5::MatValueKind::Empty:
            std::cout << "kind=empty\n";
            break;
        case hdf5::MatValueKind::Numeric:
            std::cout << "kind=numeric bytes=" << value.numeric.rawData.size() << "\n";
            break;
        case hdf5::MatValueKind::String:
            std::cout << "kind=string value=\"" << value.stringValue << "\"\n";
            break;
        case hdf5::MatValueKind::Logical:
            std::cout << "kind=logical bytes=" << value.numeric.rawData.size() << "\n";
            break;
        case hdf5::MatValueKind::Unsupported:
            std::cout << "kind=unsupported\n";
            break;
        case hdf5::MatValueKind::Cell:
            std::cout << "kind=cell count=" << value.cellElements.size() << "\n";
            for (std::size_t i = 0; i < value.cellElements.size(); ++i) {
                indent(depth + 1);
                std::cout << "cell[" << i << "]\n";
                if (value.cellElements[i]) {
                    printValue(*value.cellElements[i], depth + 2);
                } else {
                    indent(depth + 2);
                    std::cout << "<null>\n";
                }
            }
            break;
        case hdf5::MatValueKind::Struct:
            std::cout << "kind=struct fields=" << value.structFieldNames.size() << "\n";
            for (std::size_t f = 0; f < value.structFieldNames.size(); ++f) {
                indent(depth + 1);
                std::cout << "field=" << value.structFieldNames[f]
                          << " count=" << value.structFieldValues[f].size() << "\n";
                for (std::size_t i = 0; i < value.structFieldValues[f].size(); ++i) {
                    indent(depth + 2);
                    std::cout << "elem[" << i << "]\n";
                    if (value.structFieldValues[f][i]) {
                        printValue(*value.structFieldValues[f][i], depth + 3);
                    } else {
                        indent(depth + 3);
                        std::cout << "<null>\n";
                    }
                }
            }
            break;
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: hdf5_dump_value <path-to-file.mat> <variable-name>\n";
        return 1;
    }

    try {
        hdf5::Mat73Reader reader(argv[1]);
        const auto value = reader.readValue(argv[2]);
        printValue(value, 0);
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << '\n';
        return 2;
    }

    return 0;
}