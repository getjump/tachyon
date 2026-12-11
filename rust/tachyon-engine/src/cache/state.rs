//! Per-sequence GDN/PLE state laid out as one checked byte buffer.
//!
//! Memory layout is exactly [`StateLayout::regions`] order: no gaps, no
//! overlap, every region addressed through a [`RegionId`]. All reads and writes
//! are bounds-checked against their own region, so a write can never touch a
//! neighbour's state. Overflowing size math is an error, never a panic.
//!
//! The buffer lives in host memory; a caller copies regions into/out of MLX
//! arrays after each forward step using the reported offsets.

use super::error::{CacheError, CacheResult};
use super::layout::{StateKind, StateLayout, StateRegionDesc};

/// Index of one region inside a [`ByteState`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RegionId(pub u32);

#[derive(Clone, Copy, Debug)]
struct Region {
    kind: StateKind,
    layer: usize,
    offset: usize,
    len: usize,
}

/// Flat, checked byte buffer for one sequence's GDN + PLE state.
pub struct ByteState {
    data: Vec<u8>,
    regions: Vec<Region>,
}

impl ByteState {
    /// Build the state buffer for a layout, in [`StateLayout::regions`] order.
    pub fn from_layout(layout: &StateLayout) -> CacheResult<Self> {
        let descs = layout.regions()?;
        Self::from_regions(&descs)
    }

    /// Build from explicit region descriptors, rejecting overlap and overflow.
    ///
    /// Descriptors must be ordered by ascending offset. Out-of-order or
    /// overlapping descriptors are a [`CacheError::RegionOverlap`].
    pub fn from_regions(descs: &[StateRegionDesc]) -> CacheResult<Self> {
        let mut prev_end = 0usize;
        for (i, desc) in descs.iter().enumerate() {
            let end = desc
                .offset
                .checked_add(desc.len)
                .ok_or(CacheError::ArithmeticOverflow("state region end"))?;
            if i > 0 && desc.offset < prev_end {
                return Err(CacheError::RegionOverlap {
                    first: i as u32 - 1,
                    second: i as u32,
                    at: desc.offset,
                });
            }
            prev_end = end;
        }

        let mut data = Vec::new();
        data.try_reserve_exact(prev_end)
            .map_err(|_| CacheError::AllocationFailed { bytes: prev_end })?;
        data.resize(prev_end, 0);

        let mut regions = Vec::new();
        regions
            .try_reserve_exact(descs.len())
            .map_err(|_| CacheError::AllocationFailed {
                bytes: descs.len().saturating_mul(std::mem::size_of::<Region>()),
            })?;
        for desc in descs {
            regions.push(Region {
                kind: desc.kind,
                layer: desc.layer,
                offset: desc.offset,
                len: desc.len,
            });
        }
        Ok(Self { data, regions })
    }

    /// Bytes of the whole state buffer.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    pub fn region_count(&self) -> usize {
        self.regions.len()
    }

    /// Whole buffer, for a single MLX-to-host copy.
    pub fn as_bytes(&self) -> &[u8] {
        &self.data
    }

    pub fn region_len(&self, region: RegionId) -> CacheResult<usize> {
        Ok(self.region(region)?.len)
    }

    /// `(absolute byte offset, length)` of a region.
    pub fn region_bounds(&self, region: RegionId) -> CacheResult<(usize, usize)> {
        let r = self.region(region)?;
        Ok((r.offset, r.len))
    }

    pub fn region_kind(&self, region: RegionId) -> CacheResult<(StateKind, usize)> {
        let r = self.region(region)?;
        Ok((r.kind, r.layer))
    }

    /// Look up the region for one `(kind, layer)` slot.
    pub fn find(&self, kind: StateKind, layer: usize) -> CacheResult<RegionId> {
        self.regions
            .iter()
            .position(|r| r.kind == kind && r.layer == layer)
            .map(|i| RegionId(i as u32))
            .ok_or(CacheError::MissingRegion {
                kind: kind.as_str(),
                layer,
            })
    }

    /// Whole region as a slice. Writes through this slice stay inside the
    /// region by construction.
    pub fn region_bytes(&self, region: RegionId) -> CacheResult<&[u8]> {
        let r = self.region(region)?;
        Ok(&self.data[r.offset..r.offset + r.len])
    }

    /// Whole region as a mutable slice (e.g. an in-place MLX copy target).
    pub fn region_bytes_mut(&mut self, region: RegionId) -> CacheResult<&mut [u8]> {
        let r = self.region(region)?;
        Ok(&mut self.data[r.offset..r.offset + r.len])
    }

    /// Copy `src` into `region` at `offset`.
    ///
    /// `offset + src.len()` must stay inside the region; checked, never a
    /// panic, and never crossing into the next region.
    pub fn write(&mut self, region: RegionId, offset: usize, src: &[u8]) -> CacheResult<()> {
        let r = self.region(region)?;
        let end = offset
            .checked_add(src.len())
            .ok_or(CacheError::ArithmeticOverflow("state write end"))?;
        if end > r.len {
            return Err(CacheError::RegionOutOfBounds {
                region: region.0,
                offset,
                len: src.len(),
                region_len: r.len,
            });
        }
        self.data[r.offset + offset..r.offset + end].copy_from_slice(src);
        Ok(())
    }

    /// Copy `region[offset..offset + dst.len()]` into `dst`.
    pub fn read(&self, region: RegionId, offset: usize, dst: &mut [u8]) -> CacheResult<()> {
        let r = self.region(region)?;
        let end = offset
            .checked_add(dst.len())
            .ok_or(CacheError::ArithmeticOverflow("state read end"))?;
        if end > r.len {
            return Err(CacheError::RegionOutOfBounds {
                region: region.0,
                offset,
                len: dst.len(),
                region_len: r.len,
            });
        }
        dst.copy_from_slice(&self.data[r.offset + offset..r.offset + end]);
        Ok(())
    }

    /// Fill one whole region with `value`.
    pub fn fill(&mut self, region: RegionId, value: u8) -> CacheResult<()> {
        let r = self.region(region)?;
        self.data[r.offset..r.offset + r.len].fill(value);
        Ok(())
    }

    /// Zero the whole state (a fresh sequence).
    pub fn clear(&mut self) {
        self.data.fill(0);
    }

    fn region(&self, id: RegionId) -> CacheResult<Region> {
        self.regions
            .get(id.0 as usize)
            .copied()
            .ok_or(CacheError::RegionNotFound { region: id.0 })
    }
}
