#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>

#include <qant_native_computing_toolkit_info.h>

#include "docc/qant/toolkit_version.h"

using namespace docc::qant;

TEST(ToolkitVersionTest, ParseInfoHeader) {
    auto header = std::filesystem::temp_directory_path() / "docc_qant_toolkit_version_test_info.h";
    {
        std::ofstream out(header);
        out << "#ifndef QANT_NATIVE_COMPUTING_TOOLKIT_INFO_H\n"
            << "#define QANT_NATIVE_COMPUTING_TOOLKIT_INFO_H\n"
            << "#define QANT_NATIVE_COMPUTING_TOOLKIT_MAJOR_VERSION 2\n"
            << "#define QANT_NATIVE_COMPUTING_TOOLKIT_MINOR_VERSION 3\n"
            << "#endif\n";
    }
    auto version = parse_toolkit_version(header);
    std::filesystem::remove(header);

    ASSERT_TRUE(version.has_value());
    EXPECT_EQ(version->major, 2);
    EXPECT_EQ(version->minor, 3);
}

TEST(ToolkitVersionTest, ParseMissingHeader) {
    EXPECT_FALSE(parse_toolkit_version("/nonexistent/qant_native_computing_toolkit_info.h").has_value());
}

TEST(ToolkitVersionTest, InstalledVersionMatchesCompilerHeaders) {
    auto version = installed_toolkit_version();
    ASSERT_TRUE(version.has_value());
    EXPECT_EQ(version->major, QANT_NATIVE_COMPUTING_TOOLKIT_MAJOR_VERSION);
    EXPECT_EQ(version->minor, QANT_NATIVE_COMPUTING_TOOLKIT_MINOR_VERSION);
}

TEST(ToolkitVersionTest, DeprecationMessage) {
    auto message = toolkit_deprecation_message({2, 3});
    ASSERT_TRUE(message.has_value());
    EXPECT_NE(message->find("2.3 is deprecated"), std::string::npos);

    EXPECT_FALSE(toolkit_deprecation_message(SUPPORTED_TOOLKIT_VERSION).has_value());
    EXPECT_FALSE(toolkit_deprecation_message({2, 6}).has_value());
    EXPECT_FALSE(toolkit_deprecation_message({3, 0}).has_value());
}
