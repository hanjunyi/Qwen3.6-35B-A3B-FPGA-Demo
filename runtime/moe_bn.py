# Created by hanjunyi
"""Resident positive FP16 MoE routing-BN lookup; no external assets.

Adapted to local32-port BN layout: low16zero bias, high16gain. FP16 routing
weight followed by inverse binary input scale changes committed FP32 semantics.
All representable0..1 gains use table; larger finite gains use batched temporary
records, not silent CPU numerical fallback. Table initialization is setup work.
"""
import numpy as np

# Existing LM-head identity BN ends0x0d1fa140, below this independent region.
BN_BASE=0x0d200000
BN_RECORD=256
BN_ENTRIES=0x3c01
BN_TEMP=0x0d600000


def bn_chunk(first,count):
    if not 0<=first<BN_ENTRIES or not 1<=count<=BN_ENTRIES-first:
        raise ValueError('Invalid BN table chunk')
    bits=np.arange(first,first+count,dtype=np.uint32)
    return np.repeat(bits[:,None]<<16,64,axis=1).view(np.uint8).reshape(-1)


def scaled_route_gains(weights,factors):
    weights=np.asarray(weights,dtype=np.float32)
    factors=np.asarray(factors,dtype=np.float32)
    if weights.shape!=(9,) or factors.shape!=(9,) or not np.isfinite(weights).all():
        raise ValueError('Expected eight routing weights and one shared identity gain')
    if np.any(weights<0) or np.any(weights>1) or not np.isfinite(factors).all() or np.any(factors<=0):
        raise ValueError('Invalid route weights or binary scales')
    gains=(weights.astype(np.float16).astype(np.float32)/factors).astype('<f2')
    if not np.isfinite(gains).all():raise ValueError('Routing BN gain overflows FP16')
    return gains


class RoutingBN:
    def __init__(self,board):
        self.board=board
        # one record is256bytes/port for2048outputs; allocate table once/board.
        for first in range(0,BN_ENTRIES,1024):
            data=bn_chunk(first,min(1024,BN_ENTRIES-first))
            board.upload(np.broadcast_to(data,(32,len(data))),BN_BASE+first*BN_RECORD)
        self.stats={'table_bytes':32*BN_ENTRIES*BN_RECORD,'temporary_batches':0}

    def addresses(self,gains):
        gains=np.asarray(gains,dtype='<f2').reshape(-1)
        if not 1<=len(gains)<=128 or not np.isfinite(gains).all() or np.any(gains<0):
            raise ValueError('Invalid FP16 BN gains')
        bits=gains.view('<u2')
        addresses=BN_BASE+bits.astype(np.uint64)*BN_RECORD
        unsupported=bits>0x3c00
        if unsupported.any():
            records=np.repeat(bits.astype(np.uint32)[:,None]<<16,64,axis=1)
            data=records.view(np.uint8).reshape(-1)
            self.board.upload(np.broadcast_to(data,(32,len(data))),BN_TEMP)
            addresses[unsupported]=BN_TEMP+np.flatnonzero(unsupported)*BN_RECORD
            self.stats['temporary_batches']+=1
        return addresses
