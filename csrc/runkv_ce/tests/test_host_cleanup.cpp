// SPDX-License-Identifier: Apache-2.0
#include "../host_cleanup.h"

#include <iostream>
#include <string>
#include <vector>

using runkv_ce::close_exclusive_host_mapping;

void expect(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

struct FakeOwner : runkv_ce::HostCleanupState {
  bool context = true;
  std::string failure;
  std::vector<std::string> calls;
  std::shared_ptr<int> pages = std::make_shared<int>(1);

  FakeOwner() { registered = retained_context = true; }
  void call(const char* operation) {
    calls.emplace_back(operation);
    if (failure == operation) throw std::runtime_error(operation);
  }
  bool has_context() const { return context; }
  void push_context() { call("push"); }
  void synchronize() { call("drain"); }
  void unregister_host() { call("unregister"); }
  void pop_context() { call("pop"); }
  void release_context() {
    call("release_context");
    context = false;
  }
  void release_owners() {
    call("release_pages");
    pages.reset();
  }
  void close() { runkv_ce::close_host_registration(*this, *this); }
};

void successful_close() {
  auto owner = std::make_shared<FakeOwner>();
  std::weak_ptr<int> pages = owner->pages;
  // Inspect the order before letting the wrapper destroy the owner.
  owner->close();
  expect(owner->calls == std::vector<std::string>{"push", "drain", "unregister",
                                                  "pop", "release_context",
                                                  "release_pages"},
         "successful close did not drain before unregister/release");
  expect(!owner->registered && !owner->retained_context && pages.expired(),
         "successful close retained resources");
  close_exclusive_host_mapping(owner);
  expect(!owner, "wrapper retained a closed owner");
  close_exclusive_host_mapping(owner);
}

void failed_close(const std::string& failure) {
  auto owner = std::make_shared<FakeOwner>();
  owner->failure = failure;
  std::weak_ptr<int> pages = owner->pages;
  bool threw = false;
  try {
    close_exclusive_host_mapping(owner);
  } catch (const std::runtime_error& error) {
    threw = true;
    expect(error.what() == failure, "driver failure was not propagated");
  }
  expect(threw && owner && owner->cleanup_failed && !pages.expired(),
         "failed close dropped the wrapper or backing pages");
  expect(owner->retained_context, "failed close released the primary context");
  const bool unregistered = failure == "pop" || failure == "release_context";
  expect(owner->registered != unregistered, "wrong registration state");
  std::vector<std::string> expected{"push"};
  if (failure != "push") {
    expected.emplace_back("drain");
    if (failure != "drain") expected.emplace_back("unregister");
    expected.emplace_back("pop");
    if (failure == "release_context") expected.emplace_back("release_context");
  }
  expect(owner->calls == expected,
         "failed close continued destructive cleanup");
  owner->failure.clear();
  threw = false;
  try {
    close_exclusive_host_mapping(owner);
  } catch (const std::runtime_error& error) {
    threw = true;
    expect(std::string(error.what()).find("previously failed") !=
               std::string::npos,
           "failed cleanup did not remain quarantined");
  }
  expect(threw && owner->calls == expected && !pages.expired(),
         "retry touched quarantined resources");
}

void shared_owner_close() {
  auto owner = std::make_shared<FakeOwner>();
  auto queue_owner = owner;
  std::weak_ptr<int> pages = owner->pages;
  bool threw = false;
  try {
    close_exclusive_host_mapping(owner);
  } catch (const std::runtime_error& error) {
    threw = true;
    expect(std::string(error.what()).find("async queue") != std::string::npos,
           "shared owner rejection had no useful error");
  }
  expect(threw && owner && !owner->cleanup_failed && owner->calls.empty() &&
             !pages.expired(),
         "shared owner close touched resources");
  queue_owner.reset();
  close_exclusive_host_mapping(owner);
  expect(!owner && pages.expired(), "retired queue did not permit cleanup");
}

void partial_initialization() {
  auto owner = std::make_shared<FakeOwner>();
  owner->registered = false;
  owner->close();
  expect(
      owner->calls == std::vector<std::string>{"push", "pop", "release_context",
                                               "release_pages"},
      "partial initialization tried to unregister missing registration");
  auto uninitialized = std::make_shared<FakeOwner>();
  uninitialized->registered = uninitialized->retained_context = false;
  uninitialized->context = false;
  uninitialized->close();
  expect(uninitialized->calls == std::vector<std::string>{"release_pages"},
         "empty initialization called the driver");
}

int main(int argc, char** argv) {
  try {
    expect(argc == 2, "expected a test case name");
    std::string name = argv[1];
    if (name == "success")
      successful_close();
    else if (name == "shared")
      shared_owner_close();
    else if (name == "partial")
      partial_initialization();
    else
      failed_close(name);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
