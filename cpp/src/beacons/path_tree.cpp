#include "beacons/path_tree.hpp"

#include "beacons/beacon.hpp"

#include <iostream>
#include <stdexcept>

PathTree::PathTree(Beacon* scs) {
  nodes_.push_back(std::make_unique<Node>(scs));
  head_ = nodes_.back().get();
  dict_[scs->ID] = head_;
}

void PathTree::add_node(Beacon* beacon, int targetID) {
  auto it = dict_.find(targetID);
  if (it == dict_.end()) {
    std::cout << "Cannot add node as target does not exist\n";
    throw std::out_of_range("PathTree: target does not exist");
  }
  nodes_.push_back(std::make_unique<Node>(beacon));
  Node* new_node = nodes_.back().get();
  it->second->children.push_back(new_node);
  dict_[beacon->ID] = new_node;
}

std::vector<Beacon*> PathTree::get_beacon_path_to_target(int targetID) const {
  std::vector<Beacon*> path;
  if (!path_aux(head_, targetID, path)) {
    path.clear();
  }
  return path;
}

bool PathTree::path_aux(const Node* curr, int targetID, std::vector<Beacon*>& path) {
  path.push_back(curr->beacon);
  if (curr->beacon->ID == targetID) {
    return true;
  }
  for (const Node* child : curr->children) {
    if (path_aux(child, targetID, path)) {
      return true;
    }
  }
  path.pop_back();
  return false;
}
