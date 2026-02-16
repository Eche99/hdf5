#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "hdf5/mat73_reader.h"

namespace {

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error(message);
}

void expectTrue(bool condition, const std::string& message) {
    if (!condition) {
        fail(message);
    }
}

void expectNear(double actual, double expected, double eps, const std::string& message) {
    if (std::fabs(actual - expected) > eps) {
        fail(message + " (actual=" + std::to_string(actual) + ", expected=" + std::to_string(expected) + ")");
    }
}

const hdf5::MatValue* findStructFieldFirst(const hdf5::MatValue& s, const std::string& fieldName) {
    if (s.kind != hdf5::MatValueKind::Struct) {
        return nullptr;
    }

    for (std::size_t i = 0; i < s.structFieldNames.size(); ++i) {
        if (s.structFieldNames[i] != fieldName) {
            continue;
        }
        if (i >= s.structFieldValues.size() || s.structFieldValues[i].empty()) {
            return nullptr;
        }
        return s.structFieldValues[i][0].get();
    }

    return nullptr;
}

void testListVariables() {
    hdf5::Mat73Reader reader(HDF5_TEST_MAT_FILE);
    const auto vars = reader.listVariables();

    expectTrue(vars.size() == 6, "Expected 6 top-level variables");

    bool hasMeta = false;
    bool hasV0 = false;
    for (const auto& v : vars) {
        if (v.name == "meta" && v.matlabClass == "struct") {
            hasMeta = true;
        }
        if (v.name == "V0" && v.matlabClass == "double") {
            hasV0 = true;
        }
    }

    expectTrue(hasMeta, "Expected top-level struct variable 'meta'");
    expectTrue(hasV0, "Expected top-level double variable 'V0'");
}

void testNumericScalarRead() {
    hdf5::Mat73Reader reader(HDF5_TEST_MAT_FILE);
    const auto v0 = reader.readAsDouble("V0");

    expectTrue(v0.size() == 1, "Expected V0 to be a scalar");
    expectNear(v0[0], 0.14860376551757256, 1e-6, "Unexpected V0 value");
}

void testStructDecode() {
    hdf5::Mat73Reader reader(HDF5_TEST_MAT_FILE);
    const auto meta = reader.readValue("meta");

    expectTrue(meta.kind == hdf5::MatValueKind::Struct, "meta should decode as struct");
    expectTrue(meta.structFieldNames.size() == 16, "meta should contain 16 fields");

    const auto* channelName = findStructFieldFirst(meta, "ChannelName");
    expectTrue(channelName != nullptr, "Missing meta.ChannelName");
    expectTrue(channelName->kind == hdf5::MatValueKind::String, "ChannelName should decode as string");
    expectTrue(channelName->stringValue == "BLT1", "Unexpected ChannelName value");

    const auto* rxDepth = findStructFieldFirst(meta, "Rx_depth");
    expectTrue(rxDepth != nullptr, "Missing meta.Rx_depth");
    expectTrue(rxDepth->kind == hdf5::MatValueKind::Numeric, "Rx_depth should decode as numeric");

    expectTrue(rxDepth->numeric.elementType == hdf5::ElementType::Float64, "Rx_depth should be double");
    expectTrue(rxDepth->numeric.elementCount() == 6, "Rx_depth should have 6 elements");

    const auto* p = rxDepth->numeric.data<double>();
    expectTrue(p != nullptr, "Rx_depth data pointer should not be null");

    const double expected[6] = {41.0, 44.0, 47.0, 50.0, 53.0, 56.0};
    for (std::size_t i = 0; i < 6; ++i) {
        expectNear(p[i], expected[i], 1e-9, "Unexpected Rx_depth value");
    }
}

}  // namespace

int main() {
    try {
        testListVariables();
        testNumericScalarRead();
        testStructDecode();
    } catch (const std::exception& ex) {
        std::cerr << "Test failure: " << ex.what() << '\n';
        return 1;
    }

    std::cout << "All tests passed.\n";
    return 0;
}
