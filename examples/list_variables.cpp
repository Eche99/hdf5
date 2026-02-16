#include <iostream>
#include <string>

#include "hdf5/mat73_reader.h"

namespace {

std::string dimsToString(const std::vector<hsize_t>& dims) {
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

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "Usage: hdf5_list_variables <path-to-file.mat>\n";
        return 1;
    }

    try {
        hdf5::Mat73Reader reader(argv[1]);
        auto vars = reader.listVariables();

        for (const auto& v : vars) {
            std::cout << v.name;
            if (!v.matlabClass.empty()) {
                std::cout << " (" << v.matlabClass << ")";
            }
            if (!v.dimensions.empty()) {
                std::cout << " " << dimsToString(v.dimensions);
            }
            if (v.isComplex) {
                std::cout << " complex";
            }
            if (v.isEmpty) {
                std::cout << " empty";
            }
            std::cout << '\n';
        }
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << '\n';
        return 2;
    }

    return 0;
}