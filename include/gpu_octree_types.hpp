#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <glm/glm.hpp>
#include <stdexcept>

constexpr std::uint32_t kOctreeBranchFactor = 8;
constexpr std::uint32_t kOctreeMaxDepth = 16;
constexpr std::uint32_t kOctreeLeafCapacity = 1;
constexpr std::uint32_t kInvalidOctreeIndex = 0xFFFFFFFFu;

constexpr std::uint32_t kOctreeNodeFlagOccupied = 1u << 0;
constexpr std::uint32_t kOctreeNodeFlagLeaf = 1u << 1;

constexpr std::size_t CalculateOctreeNodeBufferCapacity(std::size_t objectCapacity)
{
    const std::size_t maximumCapacity =
        (std::numeric_limits<std::uint32_t>::max() - 1ull) / kOctreeMaxDepth;
    if (objectCapacity == 0 || objectCapacity > maximumCapacity)
    {
        throw std::length_error("Octree node capacity exceeds the metadata/index range");
    }
    return 1 + objectCapacity * kOctreeMaxDepth;
}

enum class GpuOctreeBuildStatus : std::uint32_t
{
    Uninitialized,
    Building,
    Empty,
    Valid,
    NodeCapacityExceeded,
    ObjectCapacityExceeded,
    InvalidBounds,
    InvalidAggregate,
    TraversalStackOverflow,
    InvalidTree,
    NonFiniteAcceleration,
};

static_assert(static_cast<std::uint32_t>(GpuOctreeBuildStatus::Empty) == 2);
static_assert(static_cast<std::uint32_t>(GpuOctreeBuildStatus::Valid) == 3);
static_assert(static_cast<std::uint32_t>(GpuOctreeBuildStatus::NodeCapacityExceeded) == 4);
static_assert(static_cast<std::uint32_t>(GpuOctreeBuildStatus::ObjectCapacityExceeded) == 5);
static_assert(static_cast<std::uint32_t>(GpuOctreeBuildStatus::InvalidBounds) == 6);
static_assert(static_cast<std::uint32_t>(GpuOctreeBuildStatus::InvalidAggregate) == 7);
static_assert(static_cast<std::uint32_t>(GpuOctreeBuildStatus::TraversalStackOverflow) == 8);
static_assert(static_cast<std::uint32_t>(GpuOctreeBuildStatus::InvalidTree) == 9);
static_assert(static_cast<std::uint32_t>(GpuOctreeBuildStatus::NonFiniteAcceleration) == 10);

struct alignas(16) GpuMassAggregate
{
    glm::dvec4 centerMass{};
};

struct GpuPoolSlot
{
    std::uint32_t parentIndex, firstChild, nextSibling, octant;
    std::uint32_t objectCount, objectIndex;
};

struct GpuPoolHeader
{
    std::uint32_t moveCount, root, nextUnused, freeHead;
    std::uint32_t liveCount, freeCount, publish, updates;
    std::uint32_t splits, merges, expansions, recycled;
};

static_assert(sizeof(GpuPoolSlot) == 24 && offsetof(GpuPoolSlot, objectCount) == 16);
static_assert(sizeof(GpuPoolHeader) == 48 && offsetof(GpuPoolHeader, liveCount) == 16);


struct alignas(16) GpuOctreeNode
{
    glm::uvec4 links{};
    glm::uvec4 range{}; // first object, count, depth, persistent pool ID
    glm::dvec4 boundsMinDiameter{};
    glm::dvec4 boundsMax{};
};

struct alignas(16) GpuOctreeMetadata
{
    glm::uvec4 counts{};
    glm::uvec4 configuration{};
    glm::dvec4 rootBoundsMinDiameter{};
    glm::dvec4 rootBoundsMax{};
};

using GpuObjectIndex = std::uint32_t;

inline GpuOctreeMetadata MakeUninitializedOctreeMetadata(std::size_t nodeCapacity)
{
    if (nodeCapacity > std::numeric_limits<std::uint32_t>::max())
    {
        throw std::length_error("Octree node capacity does not fit the metadata layout");
    }
    return {glm::uvec4(0u, 0u, 0u, kInvalidOctreeIndex),
            glm::uvec4(kOctreeMaxDepth, kOctreeLeafCapacity,
                       static_cast<std::uint32_t>(nodeCapacity),
                       static_cast<std::uint32_t>(GpuOctreeBuildStatus::Uninitialized)),
            glm::dvec4(0.0f), glm::dvec4(0.0f)};
}

static_assert(sizeof(glm::uvec4) == 16);
static_assert(sizeof(glm::vec4) == 16);
static_assert(CalculateOctreeNodeBufferCapacity(256) == 4097);
static_assert(alignof(GpuMassAggregate) == 16);
static_assert(sizeof(GpuMassAggregate) == 32);
static_assert(offsetof(GpuMassAggregate, centerMass) == 0);
static_assert(alignof(GpuOctreeNode) == 16);
static_assert(sizeof(GpuOctreeNode) == 96);
static_assert(offsetof(GpuOctreeNode, links) == 0);
static_assert(offsetof(GpuOctreeNode, range) == 16);
static_assert(offsetof(GpuOctreeNode, boundsMinDiameter) == 32);
static_assert(offsetof(GpuOctreeNode, boundsMax) == 64);
static_assert(alignof(GpuOctreeMetadata) == 16);
static_assert(sizeof(GpuOctreeMetadata) == 96);
static_assert(offsetof(GpuOctreeMetadata, counts) == 0);
static_assert(offsetof(GpuOctreeMetadata, configuration) == 16);
static_assert(offsetof(GpuOctreeMetadata, rootBoundsMinDiameter) == 32);
static_assert(offsetof(GpuOctreeMetadata, rootBoundsMax) == 64);
