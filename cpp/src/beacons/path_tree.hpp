#pragma once
// Port of beacons/SCS/path_tree.py

#include <memory>
#include <unordered_map>
#include <vector>

class Beacon;

class PathTree {
 public:
  explicit PathTree(Beacon* scs);

  // Throws std::out_of_range if targetID is not in the tree.
  void add_node(Beacon* beacon, int targetID);

  // Beacons on the path from the root (SCS) to the target, both included.
  // Empty if the target is not in the tree.
  std::vector<Beacon*> get_beacon_path_to_target(int targetID) const;

 private:
  struct Node {
    explicit Node(Beacon* b) : beacon(b) {}
    Beacon* beacon;
    std::vector<Node*> children;
  };

  static bool path_aux(const Node* curr, int targetID, std::vector<Beacon*>& path);

  std::vector<std::unique_ptr<Node>> nodes_;
  Node* head_;
  std::unordered_map<int, Node*> dict_;
};
