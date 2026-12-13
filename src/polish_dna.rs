//! Lossless donor DNA storage while polishing panels wait for consensus.

/// Uppercase ACGT is packed in place. Other bytes stay verbatim, so decoding
/// preserves ambiguous bases, case and every byte accepted by the caller.
/// Packed records have fewer bytes than bases; zero/one-base records remain
/// verbatim, making a separate encoding flag unnecessary.
#[derive(Clone)]
pub(super) struct DonorDna {
    bytes: Box<[u8]>,
    bases: usize,
}

impl DonorDna {
    pub(super) fn from_vec(mut sequence: Vec<u8>) -> Self {
        let bases = sequence.len();
        if bases > 1
            && sequence
                .iter()
                .all(|base| matches!(base, b'A' | b'C' | b'G' | b'T'))
        {
            for output in 0..bases.div_ceil(4) {
                let mut packed = 0;
                for (shift, &base) in sequence[output * 4..bases.min(output * 4 + 4)]
                    .iter()
                    .enumerate()
                {
                    let code = match base {
                        b'A' => 0,
                        b'C' => 1,
                        b'G' => 2,
                        b'T' => 3,
                        _ => unreachable!("canonical donor checked before in-place packing"),
                    };
                    packed |= code << (shift * 2);
                }
                // This output byte precedes all input for the next group.
                sequence[output] = packed;
            }
            sequence.truncate(bases.div_ceil(4));
        }
        Self {
            bytes: sequence.into_boxed_slice(),
            bases,
        }
    }

    pub(super) fn len(&self) -> usize {
        self.bases
    }

    pub(super) fn into_vec(self) -> Vec<u8> {
        if self.bytes.len() == self.bases {
            self.bytes.into_vec()
        } else {
            (0..self.bases)
                .map(|i| b"ACGT"[((self.bytes[i / 4] >> ((i % 4) * 2)) & 3) as usize])
                .collect()
        }
    }
}
