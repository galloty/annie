/*
Copyright 2026, Yves Gallot

annie is free source code, under the MIT license (see LICENSE). You can redistribute, use and/or modify it.
Please give feedback to the authors if improvement is realized. It is distributed in the hope that it will be useful.
*/

#pragma once

#include <cstdint>
#include <cmath>

#include <gmp.h>

#include "transform.h"
#include "engine.h"
#include "ocl/kernel.h"

#define finline	__attribute__((always_inline))

// p * q = 1 (mod 2^32) (Newton's method)
static constexpr uint_32 _invert(const uint_32 p)
{
	uint_32 q = 1, prev = 0;
	while (q != prev) { prev = q; q *= 2 - p * q; }
	return q;
}

// 2^32 mod p = Montgomery form of 1
static constexpr uint_32 _one(const uint_32 p) { return (uint_32)(((uint_64)(1) << 32) % p); }

// (2^32)^2 mod p
static constexpr uint_32 _rsq(const uint_32 one, const uint_32 p) { return (uint_32)((one * (uint_64)(one)) % p); }

static constexpr size_t _bitrev(const size_t i, const size_t n)
{
	size_t r = 0;
	for (size_t k = n, j = i; k > 1; k /= 2, j /= 2) r = (2 * r) | (j % 2);
	return r;
}

// The prime finite field Z/PZ
class Mod
{
public:
	finline static uint_32 _add(const uint_32 lhs, const uint_32 rhs, const uint_32 p) { return lhs + rhs - ((lhs >= p - rhs) ? p : 0); }
	finline static uint_32 _sub(const uint_32 lhs, const uint_32 rhs, const uint_32 p) { return lhs - rhs + ((lhs < rhs) ? p : 0); }

	// Montgomery multiplication by a constant: 1 mul + 2 mul_hi
	finline static uint_32 _mul_const(const uint_32 lhs, const uint_32 rhs, const uint_32 rhs_Q, const uint_32 p)
	{
		const uint_32 mp = mul_hi(lhs * rhs_Q, p);
		return _sub(mul_hi(lhs, rhs), mp, p);
	}

	// Montgomery multiplication: 2 mul + 2 mul_hi
	finline static uint_32 _mul(const uint_32 lhs, const uint_32 rhs, const uint_32 p, const uint_32 q) { return _mul_const(lhs, rhs, rhs * q, p); }

	static ZP _pow(const ZP & lhs, const uint_32 e, const size_t k)
	{
		if (e == 0) return ZP(one[k]);
		const uint_32 p = P[k], q = Q[k];
		uint_32 r = one[k], y = lhs;
		for (uint_32 i = e; i > 1; i /= 2)
		{
			if (i % 2 != 0) r = _mul(r, y, p, q);
			y = _mul(y, y, p, q);
		}
		r = _mul(r, y, p, q);
		return ZP(r);
	}

	static ZP _primroot_n(const int ln, const size_t k) { return ZP(_pow(Mod::toMonty(primroot[k], k), (P[k] - 1) >> ln, k)); }

public:
	static const size_t PSIZE = 14;
	static constexpr uint_32 P[PSIZE] = { // 2^32 > P0 > P1 > ... > P13 > 2^31
		(125u << 25) + 1, (243u << 24) + 1, (235u << 24) + 1, (29u << 27) + 1,
		(13u << 28) + 1, (193u << 24) + 1, (3u << 30) + 1, (43u << 26) + 1,
		(171u << 24) + 1, (81u << 25) + 1, (157u << 24) + 1, (151u << 24) + 1, 
		(37u << 26) + 1, (17u << 27) + 1 };
	static constexpr uint_32 Q[PSIZE] = {
		_invert(P[0]), _invert(P[1]), _invert(P[2]), _invert(P[3]),
		_invert(P[4]), _invert(P[5]), _invert(P[6]), _invert(P[7]),
		_invert(P[8]), _invert(P[9]), _invert(P[10]), _invert(P[11]),
		_invert(P[12]), _invert(P[13]) };
	static constexpr uint_32 primroot[PSIZE] = { 3, 7, 3, 3, 3, 3, 5, 3, 35, 5, 3, 3, 3, 3 };
	static constexpr uint_32 one[PSIZE] = {
		_one(P[0]), _one(P[1]), _one(P[2]), _one(P[3]),
		_one(P[4]), _one(P[5]), _one(P[6]), _one(P[7]),
		_one(P[8]), _one(P[9]), _one(P[10]), _one(P[11]),
		_one(P[12]), _one(P[13]) };
	static constexpr uint_32 rsq[PSIZE] = {
		_rsq(one[0], P[0]), _rsq(one[1], P[1]), _rsq(one[2], P[2]), _rsq(one[3], P[3]),
		_rsq(one[4], P[4]), _rsq(one[5], P[5]), _rsq(one[6], P[6]), _rsq(one[7], P[7]),
		_rsq(one[8], P[8]), _rsq(one[9], P[9]), _rsq(one[10], P[10]), _rsq(one[11], P[11]),
		_rsq(one[12], P[12]), _rsq(one[13], P[13]) };

	static int_32 get_i32(const ZP & lhs, const size_t k) { return int_32(lhs - ((lhs >= P[k] / 2) ? P[k] : 0)); }

	static ZP add(const ZP & lhs, const ZP & rhs, const size_t k) { return ZP(_add(lhs, rhs, P[k])); }
	static ZP sub(const ZP & lhs, const ZP & rhs, const size_t k) { return ZP(_sub(lhs, rhs, P[k])); }
	static ZP mul(const ZP & lhs, const ZP & rhs, const size_t k) { return ZP(_mul(lhs, rhs, P[k], Q[k])); }

	static ZP submul(const ZP & lhs, const ZP & rhs, const ZP & m, const size_t k) { return ZP(mul(sub(lhs, rhs, k), m, k)); }

	// Conversion into / out of Montgomery form
	static ZP toMonty(const ZP & lhs, const size_t k) { return ZP(mul(lhs, rsq[k], k)); }
	// static ZP fromMonty(const ZP & lhs, const size_t k) { return ZP(mul(lhs, 1, k)); }

	static ZP invert(const ZP & lhs, const size_t k) { return _pow(lhs, P[k] - 2, k); }
	static ZP norm(const int ln, const size_t k) { return ZP(P[k] - ((P[k] - 1) >> ln)); }

	// modulo x^n - 1
	static void set_roots_R(ZP * const w_R, ZP * const wi_R, const int ln, const size_t k)
	{
		const size_t n = size_t(1) << ln;

		ZP sr_s = _primroot_n(ln - 1, k), sr_si = invert(sr_s, k);	// (-1)^{1/s}
		for (size_t s = n / 4; s >= 1; s /= 2)
		{
			ZP t_j = one[k], ti_j = one[k];
			for (size_t j = 0; j < s; ++j)
			{
				const size_t jr = _bitrev(j, s);
				w_R[s + jr] = t_j; wi_R[s + jr] = ti_j;
				t_j = mul(t_j, sr_s, k); ti_j = mul(ti_j, sr_si, k);
			}

			sr_s = mul(sr_s, sr_s, k); sr_si = mul(sr_si, sr_si, k);
		}

		w_R[0] = Mod::toMonty(w_R[1], k);
	}

	// modulo x^n + 1
	static void set_roots_Q(ZP * const w_Q, ZP * const wi_Q, const int ln, const size_t k)
	{
		const size_t n = size_t(1) << ln;

		ZP sr_2s = _primroot_n(ln, k), sr_2si = invert(sr_2s, k);	// (-1)^{1/2s}
		for (size_t s = n / 4; s >= 1; s /= 2)
		{
			const ZP sr_s = mul(sr_2s, sr_2s, k), sr_si = mul(sr_2si, sr_2si, k);	// (-1)^{1/s}

			ZP t_j = sr_2s, ti_j = sr_2si;
			for (size_t j = 0; j < s; ++j)
			{
				const size_t jr = _bitrev(j, s);
				w_Q[s + jr] = t_j; wi_Q[s + jr] = ti_j;
				t_j = mul(t_j, sr_s, k); ti_j = mul(ti_j, sr_si, k);
			}

			sr_2s = sr_s; sr_2si = sr_si;
		}

		w_Q[0] = Mod::toMonty(w_Q[1], k);
	}
};

template<size_t SIZE>
class RNS
{
protected:
	ZP _r[SIZE];

	RNS & _add(const RNS & rhs) { for (size_t k = 0; k < SIZE; ++k) _r[k] = Mod::add(_r[k], rhs._r[k], k); return *this; }
	RNS & _sub(const RNS & rhs) { for (size_t k = 0; k < SIZE; ++k) _r[k] = Mod::sub(_r[k], rhs._r[k], k); return *this; }
	RNS & _mul(const RNS & rhs) { for (size_t k = 0; k < SIZE; ++k) _r[k] = Mod::mul(_r[k], rhs._r[k], k); return *this; }

	RNS & _toMonty() { for (size_t k = 0; k < SIZE; ++k) _r[k] = Mod::toMonty(_r[k], k); return *this; }

public:
	explicit RNS(const uint_32 n) { for (size_t k = 0; k < SIZE; ++k) _r[k] = ZP(n); }
	explicit RNS(const uint_32 * const n) { for (size_t k = 0; k < SIZE; ++k) _r[k] = ZP(n[k]); }

	const ZP & get_r(const size_t k) const { return _r[k]; }
};

class RNS1 : public RNS<1>
{
public:
	typedef int_32 big_type;

private:
	// Chinese remainder theorem
	finline int_32 garner1() const { return Mod::get_i32(_r[0], 0); }

public:
	explicit RNS1(const uint_32 n) : RNS(n) {}
	explicit RNS1(const uint_32 * const n) : RNS(n) {}

	big_type getS_i() const { return garner1(); }
};

class RNS2 : public RNS<2>
{
public:
	typedef int_64 big_type;

private:
	// Chinese remainder theorem
	finline int_64 garner2() const
	{
		static const uint_32 P0 = Mod::P[0], P1 = Mod::P[1];
		static const ZP INVP1_P0 = Mod::invert(Mod::toMonty(P1, 0), 0);	// P2 < P1

		// convert to mixed-radix representation
		const uint_32 u1 = _r[1];
		const uint_32 u0 = Mod::submul(_r[0], u1, INVP1_P0, 0);
		const int_32 i0 = (u0 > P0 / 2) ? (int_32)(u0 - P0) : (int_32)(u0);

		return (int_64)(P1) * i0 + u1;
	}

public:
	explicit RNS2(const uint_32 n) : RNS(n) {}
	explicit RNS2(const uint_32 * const n) : RNS(n) {}

	big_type getS_i() const { return garner2(); }
};

class RNS4 : public RNS<4>
{
public:
	typedef int_128 big_type;

private:
	finline int_128 garner4() const
	{
		static const uint_32 P0 = Mod::P[0], P1 = Mod::P[1], P2 = Mod::P[2], P3 = Mod::P[3];
		static const uint_64 P23 = P2 * (uint_64)(P3);
		static const ZP INVP1_P0 = Mod::invert(Mod::toMonty(P1, 0), 0);
		static const ZP INVP2_P0 = Mod::invert(Mod::toMonty(P2, 0), 0);
		static const ZP INVP3_P0 = Mod::invert(Mod::toMonty(P3, 0), 0);
		static const ZP INVP2_P1 = Mod::invert(Mod::toMonty(P2, 1), 1);
		static const ZP INVP3_P1 = Mod::invert(Mod::toMonty(P3, 1), 1);
		static const ZP INVP3_P2 = Mod::invert(Mod::toMonty(P3, 2), 2);

		// convert to mixed-radix representation, we must have P3 < P2 < P1 < P0
		const uint_32 u3 = _r[3];
		const uint_32 u2 = Mod::submul(_r[2], u3, INVP3_P2, 2);
		const uint_32 u1 = Mod::submul(Mod::submul(_r[1], u3, INVP3_P1, 1), u2, INVP2_P1, 1);
		const uint_32 u0 = Mod::submul(Mod::submul(Mod::submul(_r[0], u3, INVP3_P0, 0), u2, INVP2_P0, 0), u1, INVP1_P0, 0);
		const int_32 i0 = (u0 > P0 / 2) ? (int_32)(u0 - P0) : (int_32)(u0);

		const int_64 i01 = (int_64)(P1) * i0 + u1;
		const uint_64 u23 = (uint_64)(P3) * u2 + u3;
		return int_128::mad(P23, i01, u23);
	}

public:
	explicit RNS4(const uint_32 n) : RNS(n) {}
	explicit RNS4(const uint_32 * const n) : RNS(n) {}

	RNS4 toMonty() const { RNS4 r = *this; r._toMonty(); return r; }
	void encode(const ZP & rhs, const RNS4 & base) { _mul(base); _add(RNS4(rhs)); }

	big_type getS_i() const { return garner4(); }
};

class RNS8 : public RNS<8>
{
public:
	typedef int_256 big_type;

private:
	finline big_type garner8() const
	{
		static const uint_32 P0 = Mod::P[0], P1 = Mod::P[1], P2 = Mod::P[2], P3 = Mod::P[3], P4 = Mod::P[4], P5 = Mod::P[5], P6 = Mod::P[6], P7 = Mod::P[7];
		static const uint_64 P23 = P2 * (uint_64)(P3), P45 = P4 * (uint_64)(P5), P67 = P6 * (uint_64)(P7);
		static const uint_128 P4567 = uint_128::mul(P45, P67);
		static const ZP INVP1_P0 = Mod::invert(Mod::toMonty(P1, 0), 0);
		static const ZP INVP2_P0 = Mod::invert(Mod::toMonty(P2, 0), 0);
		static const ZP INVP3_P0 = Mod::invert(Mod::toMonty(P3, 0), 0);
		static const ZP INVP4_P0 = Mod::invert(Mod::toMonty(P4, 0), 0);
		static const ZP INVP5_P0 = Mod::invert(Mod::toMonty(P5, 0), 0);
		static const ZP INVP6_P0 = Mod::invert(Mod::toMonty(P6, 0), 0);
		static const ZP INVP7_P0 = Mod::invert(Mod::toMonty(P7, 0), 0);
		static const ZP INVP2_P1 = Mod::invert(Mod::toMonty(P2, 1), 1);
		static const ZP INVP3_P1 = Mod::invert(Mod::toMonty(P3, 1), 1);
		static const ZP INVP4_P1 = Mod::invert(Mod::toMonty(P4, 1), 1);
		static const ZP INVP5_P1 = Mod::invert(Mod::toMonty(P5, 1), 1);
		static const ZP INVP6_P1 = Mod::invert(Mod::toMonty(P6, 1), 1);
		static const ZP INVP7_P1 = Mod::invert(Mod::toMonty(P7, 1), 1);
		static const ZP INVP3_P2 = Mod::invert(Mod::toMonty(P3, 2), 2);
		static const ZP INVP4_P2 = Mod::invert(Mod::toMonty(P4, 2), 2);
		static const ZP INVP5_P2 = Mod::invert(Mod::toMonty(P5, 2), 2);
		static const ZP INVP6_P2 = Mod::invert(Mod::toMonty(P6, 2), 2);
		static const ZP INVP7_P2 = Mod::invert(Mod::toMonty(P7, 2), 2);
		static const ZP INVP4_P3 = Mod::invert(Mod::toMonty(P4, 3), 3);
		static const ZP INVP5_P3 = Mod::invert(Mod::toMonty(P5, 3), 3);
		static const ZP INVP6_P3 = Mod::invert(Mod::toMonty(P6, 3), 3);
		static const ZP INVP7_P3 = Mod::invert(Mod::toMonty(P7, 3), 3);
		static const ZP INVP5_P4 = Mod::invert(Mod::toMonty(P5, 4), 4);
		static const ZP INVP6_P4 = Mod::invert(Mod::toMonty(P6, 4), 4);
		static const ZP INVP7_P4 = Mod::invert(Mod::toMonty(P7, 4), 4);
		static const ZP INVP6_P5 = Mod::invert(Mod::toMonty(P6, 5), 5);
		static const ZP INVP7_P5 = Mod::invert(Mod::toMonty(P7, 5), 5);
		static const ZP INVP7_P6 = Mod::invert(Mod::toMonty(P7, 6), 6);

		// convert to mixed-radix representation, we must have P7 < P6 < P5 < P4 < P3 < P2 < P1 < P0
		const uint_32 u7 = _r[7];
		const ZP u6 = Mod::submul(_r[6], u7, INVP7_P6, 6);
		const ZP u5 = Mod::submul(Mod::submul(_r[5], u7, INVP7_P5, 5), u6, INVP6_P5, 5);
		const ZP u4 = Mod::submul(Mod::submul(Mod::submul(_r[4], u7, INVP7_P4, 4), u6, INVP6_P4, 4), u5, INVP5_P4, 4);
		const ZP u3 = Mod::submul(Mod::submul(Mod::submul(Mod::submul(_r[3], u7, INVP7_P3, 3), u6, INVP6_P3, 3), u5, INVP5_P3, 3), u4, INVP4_P3, 3);
		const ZP u2 = Mod::submul(Mod::submul(Mod::submul(Mod::submul(Mod::submul(_r[2], u7, INVP7_P2, 2), u6, INVP6_P2, 2), u5, INVP5_P2, 2), u4, INVP4_P2, 2), u3, INVP3_P2, 2);
		const ZP u1 = Mod::submul(Mod::submul(Mod::submul(Mod::submul(Mod::submul(Mod::submul(_r[1], u7, INVP7_P1, 1), u6, INVP6_P1, 1), u5, INVP5_P1, 1), u4, INVP4_P1, 1), u3, INVP3_P1, 1), u2, INVP2_P1, 1);
		const ZP u0 = Mod::submul(Mod::submul(Mod::submul(Mod::submul(Mod::submul(Mod::submul(Mod::submul(_r[0], u7, INVP7_P0, 0), u6, INVP6_P0, 0), u5, INVP5_P0, 0), u4, INVP4_P0, 0), u3, INVP3_P0, 0), u2, INVP2_P0, 0), u1, INVP1_P0, 0);
		const int_32 i0 = (u0 > P0 / 2) ? (int_32)(u0 - P0) : (int_32)(u0);

		const int_64 i01 = (int_64)(P1) * i0 + u1;
		const uint_64 u23 = (uint_64)(P3) * u2 + u3, u45 = (uint_64)(P5) * u4 + u5, u67 = (uint_64)(P7) * u6 + u7;
		const int_128 i0123 = int_128::mad(P23, i01, u23);
		const uint_128 u4567 = uint_128::mad(P67, u45, u67);
		return int_256::mad(P4567, i0123, u4567);
	}

public:
	explicit RNS8(const uint_32 n) : RNS(n) {}
	explicit RNS8(const uint_32 * const n) : RNS(n) {}

	RNS8 toMonty() const { RNS8 r = *this; r._toMonty(); return r; }
	void encode(const ZP & rhs, const RNS8 & base) { _mul(base); _add(RNS8(rhs)); }

	big_type getS_i() const { return garner8(); }
};

#define CLASS_RNS(K) \
class RNS##K : public RNS<K> \
{ \
public: \
	explicit RNS##K(const uint_32 n) : RNS(n) {} \
 \
	RNS##K toMonty() const { RNS##K r = *this; r._toMonty(); return r; } \
	void encode(const ZP & rhs, const RNS##K & base) { _mul(base); _add(RNS##K(rhs)); } \
};

CLASS_RNS(3);
CLASS_RNS(5);
CLASS_RNS(6);
CLASS_RNS(7);


#define ENCODE_BUF(K) \
const RNS##K rbase = RNS##K(1u << lbase).toMonty(); \
for (size_t i = 0; i < n; ++i) \
{ \
	size_t j = pck_factor - 1; \
	RNS##K r = RNS##K(buf[j * n + i]); while (j > 0) {--j; r.encode(buf[j * n + i], rbase); } \
	for (size_t k = 0; k < K; ++k) buf[k * n + i] = r.get_r(k); \
}

#define DECODE_BUF(S) \
RNS##S::big_type f = RNS##S::big_type(0u); \
size_t bit_index = 0; \
for (size_t i = 0; i < n; ++i) \
{ \
	uint_32 u[S]; for (size_t l = 0; l < S; ++l) u[l] = buf[l * n + i]; \
	f += RNS##S(u).getS_i(); \
 \
	for (size_t j = 0; j < S / 2; ++j) \
	{ \
		const uint_64 r = (uint_64)(f) & (base2 - 1); \
		f >>= 2 * lbase; \
		write_word(y_ptr, bit_index, r); \
		bit_index += size_t(2 * lbase); \
	} \
} \
fr = long(f);

template<int LN>
class transformGPU : public transform
{
private:
	static const size_t Reg_w_R = 3, Reg_w_Q = 4, Reg_N_Q = 5, Reg_Ninv_R = 6, Reg_t_Q = 7, Reg_t = 8, Reg_one = 9, Reg_count = 10;
	engine<LN> _engine;
	const int _lbase;
	const size_t _prm_count, _pck_factor;
	bool _init_failed = false;
	mpz_t _Nz;
	ZP * _buf = nullptr;
	std::string _hinfo;

private:
	finline static constexpr mp_limb_t read_limb(const mp_limb_t * const x_ptr, const size_t x_size, const size_t i)
	{
		return (i < x_size) ? x_ptr[i] : 0;
	}

	finline static constexpr uint_32 read_word(const mp_limb_t * const x_ptr, const size_t x_size, const size_t bit_index)
	{
		const size_t limb_index = bit_index / 64;
		const int limb_shift = int(bit_index % 64);
		const mp_limb_t rl = read_limb(x_ptr, x_size, limb_index), rh = read_limb(x_ptr, x_size, limb_index + 1);
		mp_limb_t r = rl >> limb_shift;
		if (limb_shift != 0) r |= rh << (64 - limb_shift);
		return uint_32(r);
	}

	finline static constexpr void write_word(mp_limb_t * const x_ptr, const size_t bit_index, const uint_64 r)
	{
		const size_t limb_index = bit_index / 64;
		const int limb_shift = int(bit_index % 64);
		x_ptr[limb_index] |= mp_limb_t(r) << limb_shift;
		if (limb_shift != 0) x_ptr[limb_index + 1] |= mp_limb_t(r) >> (64 - limb_shift);
	}

	void set_mpz(const size_t reg_y, const mpz_t & x)
	{
		const size_t n = size_t(1) << LN;
		const int lbase = _lbase;
		const uint_32 base = 1u << lbase;
		const size_t prm_count = _prm_count, pck_factor = _pck_factor;
		ZP * const buf = _buf;

		const size_t x_size = mpz_size(x);
		const mp_limb_t * const x_ptr = mpz_limbs_read(x);

		size_t bit_index = 0;
		for (size_t i = 0; i < n; ++i)
		{
			for (size_t l = 0; l < pck_factor; ++l)
			{
				buf[l * n + i] = read_word(x_ptr, x_size, bit_index) & (base - 1);
				bit_index += size_t(lbase);
			}
		}

		if (prm_count == 2)
		{
			for (size_t i = 0; i < n; ++i)
			{
				const RNS2 r = RNS2(buf[0 * n + i]);
				for (size_t k = 0; k < 2; ++k) buf[k * n + i] = r.get_r(k);
			}
		}
		else if (prm_count == 3) { ENCODE_BUF(3); }
		else if (prm_count == 4) { ENCODE_BUF(4); }
		else if (prm_count == 5) { ENCODE_BUF(5); }
		else if (prm_count == 6) { ENCODE_BUF(6); }
		else if (prm_count == 7) { ENCODE_BUF(7); }
		else if (prm_count == 8) { ENCODE_BUF(8); }
		else {}	// TODO

		for (size_t k = 0; k < prm_count; ++k) _engine.write_memory(k * Reg_count + reg_y, &buf[k * n]);
	}

	void get_mpz(mpz_t & y, const size_t reg_x)
	{
		const size_t n = size_t(1) << LN;
		const size_t pck_factor = _pck_factor;
		const int lbase = _lbase, lbase_pck = int(pck_factor) * lbase;
		const uint_32 base = 1u << lbase;
		const uint_64 base2 = base * uint_64(base);
		ZP * const buf = _buf;

		for (size_t l = 0; l < pck_factor; ++l) _engine.read_memory(l * Reg_count + reg_x, &buf[l * n]);

		const size_t y_size = (size_t(lbase_pck) << LN) / 64 + 2;
		mp_limb_t * const y_ptr = mpz_limbs_write(y, mp_size_t(y_size));
		for (size_t i = 0; i < y_size; ++i) y_ptr[i] = 0;

		long fr = 0;
		if (pck_factor == 1)
		{
			RNS1::big_type f = 0;
			size_t bit_index = 0;
			for (size_t i = 0; i < n; ++i)
			{
				f += RNS1(buf[i]).getS_i();
				const uint_32 r = uint_32(f) & (base - 1);
				f >>= lbase;
				write_word(y_ptr, bit_index, r);
				bit_index += size_t(lbase);
			}
			fr = long(f);
		}
		else if (pck_factor == 2) { DECODE_BUF(2); }
		else if (pck_factor == 4) { DECODE_BUF(4); }
		else if (pck_factor == 8) { DECODE_BUF(8); }
		else {}	// TODO

		mp_size_t s = mp_size_t(y_size);
		while ((s > 0) && (y_ptr[s - 1] == 0)) --s;
 		mpz_limbs_finish(y, s);

		if (fr != 0)
		{
			mpz_t t; mpz_init_set_si(t, fr);
			mpz_mul_2exp(t, t, mp_bitcnt_t(lbase_pck) << LN);
			mpz_add(y, y, t);
			mpz_clear(t);
		}
	}

	finline void NTT_forward8(const size_t reg_x, const size_t reg_w)
	{
		if (LN <= 12) _engine.forward8_0(reg_x, reg_w);
		else if (LN <= 16) _engine.forward64_0(reg_x, reg_w);
		else _engine.forward512_0(reg_x, reg_w);

		if (LN >= 21) _engine.forward8(reg_x, reg_w, LN - 3 - 9, 512);
	}

	finline void NTT_inverse8(const size_t reg_x, const size_t reg_w)
	{
		if (LN >= 21) _engine.backward8(reg_x, reg_w, LN - 3 - 9, 512);

		if (LN <= 12) _engine.backward8_0(reg_x, reg_w);
		else if (LN <= 16) _engine.backward64_0(reg_x, reg_w);
		else _engine.backward512_0(reg_x, reg_w);
	}

	finline void NTT_forward(const size_t reg_x, const size_t reg_w)
	{
		NTT_forward8(reg_x, reg_w);
		_engine.fwd(reg_x, reg_w);
	}

	finline void square(const size_t reg_x, const size_t reg_w)
	{
		NTT_forward8(reg_x, reg_w);
		_engine.square(reg_x, reg_w);
		NTT_inverse8(reg_x, reg_w);
	}

	finline void mul_const(const size_t reg_y, const size_t reg_x, const size_t reg_w)
	{
		NTT_forward8(reg_y, reg_w);
		_engine.mul(reg_y, reg_x, reg_w);
		NTT_inverse8(reg_y, reg_w);
	}

	finline void mul(const size_t reg_y, const size_t reg_x, const size_t reg_w)
	{
		NTT_forward(reg_x, reg_w);
		mul_const(reg_y, reg_x, reg_w);
	}

	finline void carry_mul(const size_t reg_x, const uint_32 a, const bool nega)
	{
		_engine.carry_mul(reg_x, a);
		_engine.carry_complete(reg_x, nega);
	}

	finline void carry_sub(const size_t reg_x, const size_t reg_y, const bool nega)
	{
		_engine.carry_sub(reg_x, reg_y);
		_engine.carry_complete(reg_x, nega);
	}

	finline void mod_Q(const size_t reg_x) { _engine.mod_Q(reg_x); }
	finline void mod_R_add2(const size_t reg_x) { _engine.mod_R_add2(reg_x); }

	finline void set(const size_t reg_y, const size_t reg_x) { _engine.set(reg_y, reg_x); }

	// Montgomery-McLaughlin-Gallot-Woltman multiplication

	// void display(const size_t reg, const char * const str)
	// {
	// 	const size_t n = size_t(1) << LN;
	// 	ZP * const buf = _buf;
	// 	for (size_t i = 0; i < 4; ++i) _engine.read_memory(i * Reg_count + reg, buf, 1);
	// 	std::cout << str << ": ";
	// 	for (size_t i = 0; i < n; ++i)
	// 	{
	// 		std::cout << "(" << buf[0 * n + i].get() << ", " << buf[1 * n + i].get() << ", " << buf[2 * n + i].get() << ", " << buf[3 * n + i].get() << ")";
	// 	}
	// 	std::cout << std::endl;
	// }

	void reduceMMGW(const size_t dst)
	{
		// m' = t_R * Ninv mod R (dst = t_R)
		mul_const(dst, Reg_Ninv_R, Reg_w_R);
 		carry_mul(dst, 1, false);

		// 0 <= m' < R is a necessary condition, m' += 2
		mod_R_add2(dst);

		// x = x * N_Q - t_Q mod Q
		mul_const(dst, Reg_N_Q, Reg_w_Q);
 		carry_sub(dst, Reg_t_Q, true);

		// 0 <= dst < Q is a necessary condition
		mod_Q(dst);
	}

	void mulMMGW(const size_t dst, const size_t src)
	{
		// t_Q = x * y mod Q
		set(Reg_t_Q, dst);
		set(Reg_t, src);
		mul(Reg_t_Q, Reg_t, Reg_w_Q);
 		carry_mul(Reg_t_Q, 1, true);

		// dst = x * y mod R
		set(Reg_t, src);
		mul(dst, Reg_t, Reg_w_R);
 		carry_mul(dst, 1, false);

		reduceMMGW(dst);
	}

	void squareMMGW(const uint_32 a)
	{
		// t_Q = a * x^2 mod Q
		set(Reg_t_Q, Reg0);
		square(Reg_t_Q, Reg_w_Q);
 		carry_mul(Reg_t_Q, a, true);

		// Reg0 = a * x^2 mod R
		square(Reg0, Reg_w_R);
 		carry_mul(Reg0, a, false);

		reduceMMGW(Reg0);
	}

public:
	void set1() override
	{
		_engine.set(Reg0, Reg_one);
	}

	void get(mpz_t & z, const size_t src) override
	{
		// Conversion out of Montgomery-McLaughlin-Gallot-Woltman form
		_engine.set(Reg_t_Q, src);
		_engine.set(Reg_t, src);
		reduceMMGW(Reg_t);
		get_mpz(z, Reg_t);

		// 0 <= z < N
		mpz_mod(z, z, _Nz);
	}

	void copy(const size_t dst, const size_t src) override
	{
		_engine.set(dst, src);
	}

	void square_mul(const int32_t a) override
	{
		squareMMGW(uint_32(a));
	}

	void mul(const size_t dst, const size_t src) override
	{
		mulMMGW(dst, src);
	}

	bool init_failed() const override { return _init_failed; }
	void get_factor(mpz_t & z) const override { mpz_set(z, _Nz); }

	bool has_checkpoint() const override { return true; }

	bool read_checkpoint(file & cfile) override
	{
		const size_t n = size_t(1) << LN;
		ZP * const buf = _buf;

		uint32_t prm_count; if (!cfile.read(reinterpret_cast<char *>(&prm_count), sizeof(prm_count))) return false;
		if (prm_count != _prm_count) return false;
		uint32_t n32; if (!cfile.read(reinterpret_cast<char *>(&n32), sizeof(n32))) return false;
		if (n32 != n) return false;

		for (size_t k = 0; k < _prm_count; ++k)
		{
			if (!cfile.read(reinterpret_cast<char *>(buf), 2 * n * sizeof(ZP))) return false;
			_engine.write_memory(k * Reg_count + Reg0, buf, 2);
		}
		return true;
	}

	void save_checkpoint(file & cfile) override
	{
		const size_t n = size_t(1) << LN;
		ZP * const buf = _buf;

		const uint32_t prm_count = uint32_t(_prm_count);
		if (!cfile.write(reinterpret_cast<const char *>(&prm_count), sizeof(prm_count))) return;
		const uint32_t n32 = uint32_t(n);
		if (!cfile.write(reinterpret_cast<const char *>(&n32), sizeof(n32))) return;

		for (size_t k = 0; k < _prm_count; ++k)
		{
			_engine.read_memory(k * Reg_count + Reg0, buf, 2);
			if (!cfile.write(reinterpret_cast<const char *>(buf), 2 * n * sizeof(ZP))) return;
		}
	}

public:
	transformGPU(const mpz_t & N, const size_t device_id, const int lbase, const size_t prm_count, const size_t pck_factor)
		: transform(), _engine(device_id, prm_count, pck_factor), _lbase(lbase), _prm_count(prm_count), _pck_factor(pck_factor)
	{
		const size_t n = size_t(1) << LN;
		const mp_bitcnt_t lbase_pck = mp_bitcnt_t(pck_factor) * mp_bitcnt_t(lbase);

		_buf = new ZP[prm_count * n];

		mpz_t R, t; mpz_inits(_Nz, R, t, nullptr);

		mpz_set_ui(R, 1); mpz_mul_2exp(R, R, lbase_pck << LN); mpz_sub_ui(R, R, 1);
		if (mpz_invert(t, N, R) == 0)
		{
			mpz_gcd(_Nz, N, R);
			_init_failed = true;
			mpz_clears(R, t, nullptr);
			return;
		}

		std::ostringstream src;

		src << "#define LN_SZ\t" << LN << std::endl;
		src << "#define N_SZ\t" << n << "u" << std::endl;
		src << "#define LBASE\t" << lbase << std::endl;
		src << "#define PRM_COUNT\t" << prm_count << std::endl;
		src << "#define PCK_FACTOR\t" << pck_factor << std::endl;

		for (size_t k = 0; k < Mod::PSIZE; ++k)
		{
			src << "#define P" << k << "\t" << Mod::P[k] << "u" << std::endl;
			src << "#define Q" << k << "\t" << Mod::Q[k] << "u" << std::endl;
			src << "#define RSQ" << k << "\t" << Mod::rsq[k] << "u" << std::endl;
		}

		// Not converted into Montgomery form such that output is converted out of MF
		src << "#define CNORM\tconst uint c_norm[" << prm_count << "] = { " << Mod::norm(LN - 1, 0) << "u";
		for (size_t k = 1; k < prm_count; ++k) src << ", " << Mod::norm(LN - 1, k) << "u";
		src << " };" << std::endl;

		const ZP base = 1u << lbase;
		src << "#define CBASE\tconst uint c_base[" << prm_count << "] = { " << Mod::toMonty(base, 0) << "u";
		for (size_t k = 1; k < prm_count; ++k) src << ", " << Mod::toMonty(base, k) << "u";
		src << " };" << std::endl;

		const ZP rbase_0 = Mod::toMonty(base, 0);
		ZP rbase_pck_0 = ZP(base); for (size_t l = 1; l < pck_factor; ++l) rbase_pck_0 = Mod::mul(rbase_pck_0, rbase_0, 0);
		src << "#define CBASE_PCK\tconst uint c_base_pck[" << prm_count << "] = { " << rbase_pck_0 << "u";
		for (size_t k = 1; k < prm_count; ++k)
		{
			const ZP rbase_k = Mod::toMonty(base, k);
			ZP rbase_pck_k = ZP(base); for (size_t l = 1; l < pck_factor; ++l) rbase_pck_k = Mod::mul(rbase_pck_k, rbase_k, k);
			src << ", " << rbase_pck_k << "u";
		}
		src << " };" << std::endl;

		for (size_t i = 1; i < prm_count; ++i)
		{
			for (size_t j = 0; j < i; ++j)
			{
				src << "#define INVP" << i << "_P" << j << "\t" << Mod::invert(Mod::toMonty(Mod::P[i], j), j) << "u" << std::endl;
			}
		}

		const uint_128 P4567 = uint_128::mul(Mod::P[4] * uint_64(Mod::P[5]), Mod::P[6] * uint_64(Mod::P[7]));
		src << "#define P4567_LO\t" << P4567.lo() << "ul"  << std::endl;
		src << "#define P4567_HI\t" << P4567.hi() << "ul"  << std::endl;

		src << "#define CARRY_LENGTH\t" << CARRY_LENGTH << "u"  << std::endl;
		src << "#define CARRY_WG_SZ\t" << _engine.get_carry_workgroup_size() << "u" << std::endl;

		src << "#define Z_OFFSET\t" << (Reg_count * n) << "u" << std::endl;

		src << "#define BLK16\t" << BLK16 << std::endl;
		src << "#define BLK32\t" << BLK32 << std::endl;
		src << "#define BLK64\t" << BLK64 << std::endl;
		src << "#define BLK128\t" << BLK128 << std::endl;
		src << "#define BLK256\t" << BLK256 << std::endl;
		src << "#define BLK512\t" << BLK512 << std::endl;
		src << "#define BLK1024\t" << BLK1024 << std::endl;
		src << "#define BLK2048\t" << BLK2048 << std::endl;

		src << "#define CHUNK64\t" << CHUNK64 << std::endl;
		src << "#define CHUNK512\t" << CHUNK512 << std::endl;

		if (!_engine.readOpenCL("ocl/kernel.cl", "src/ocl/kernel.h", "src_ocl_kernel", src)) src << src_ocl_kernel;

		_engine.loadProgram(src.str());
		_engine.alloc_memory(Reg_count);
		_engine.create_kernels();

		for (size_t k = 0; k < prm_count; ++k)
		{
			Mod::set_roots_R(&_buf[0 * (n / 2)], &_buf[1 * (n / 2)], LN, k);
			Mod::set_roots_Q(&_buf[2 * (n / 2)], &_buf[3 * (n / 2)], LN, k);
			_engine.write_memory(k * Reg_count + Reg_w_R, _buf, 2);
		}

		mpz_set(_Nz, N);
		set_mpz(Reg_N_Q, N);
		NTT_forward(Reg_N_Q, Reg_w_Q);
		set_mpz(Reg_Ninv_R, t);
		NTT_forward(Reg_Ninv_R, Reg_w_R);

		// The Montgomery-McLaughlin-Gallot-Woltman form of x is R/2 * x mod N
		mpz_mod(t, R, N);
		if (mpz_odd_p(t) != 0) mpz_add(t, t, N);
		mpz_div_2exp(t, t, 1);
		set_mpz(Reg_one, t);

		mpz_clears(R, t, nullptr);

		std::ostringstream ssi; ssi << get_type() << std::endl << get_data_size() << ", " << get_cache_size();
		_hinfo = ssi.str();
	}

	virtual ~transformGPU()
	{
		mpz_clear(_Nz);

		_engine.release_kernels();
		_engine.release_memory();
		_engine.clearProgram();

		delete[] _buf;
	}

	std::string get_type() const override { return _engine.getType(); }

	std::string get_data_size() const override
	{
		const size_t data_size = _engine.get_data_size();
		std::ostringstream ss; ss << "data size: ";
		if (data_size < (10u << 20)) ss << data_size / (1u << 10) << " KB"; else ss << data_size / (1u << 20) << " MB";
		return ss.str();
	}

	std::string get_cache_size() const override
	{
		const size_t cache_size = _engine.get_cache_size();
		std::ostringstream ss; ss << "cache size: ";
		if (cache_size < (10u << 20)) ss << cache_size / (1u << 10) << " KB"; else ss << cache_size / (1u << 20) << " MB";
		return ss.str();
	}

	std::string get_info_short() const override
	{
		const size_t n = size_t(1) << LN;
		std::ostringstream ss; ss << _prm_count << "-prime NTT of length " << n << ", packed-base = 2^{" << _pck_factor << "x" << _lbase << "}";
		return (ss.str());
	}

	std::string get_info() const override
	{
		std::ostringstream ss; ss << "Montgomery-McLaughlin-Gallot-Woltman reduction, " << get_info_short() << std::endl << _hinfo << std::endl;
		return (ss.str());
	}
};

inline void gen_garner(const int n)
{
	std::cout << "INLINE big_type garner" << n << "(const ZP r0";
	for (int i = 1; i < n; ++i) std::cout << ", const ZP r" << i;
	std::cout << ")" << std::endl << "{"  << std::endl;
	std::cout << "\t// convert to mixed-radix representation, we must have P";
	for (int i = n - 1; i > 0; --i) std::cout << i << " < P";
	std::cout << "0" << std::endl;

	std::cout << "\tconst uint_32 u" << n - 1 << " = r" << n - 1 << ";" << std::endl;
	for (int i = n - 2; i >= 0; --i)
	{
		std::cout << "\tconst ZP p" << i << " = g_pq[" << i << "].s0;" << std::endl;
		std::cout << "\tconst ZP u" << i << " = ";
		for (int j = 0; j < n - 1 - i; ++j) std::cout << "submulmod(";
		std::cout << "r" << i;

		for (int j = 0; j < n - 1 - i; ++j) std::cout << ", u" << n - 1 - j << ", INVP" << n - 1 - j << "_P" << i << ", p" << i << ", Q" << i << ")";
		std::cout << ";" << std::endl;
	}
	std::cout << "\tconst int_32 i0 = (u0 > p0 / 2) ? (int_32)(u0 - p0) : (int_32)(u0);" << std::endl;
	std::cout << "}" << std::endl << std::endl;
	std::cout << "INLINE big_type getK_i(const RNS_K r) { return garner" << n << "(r.r[0";
	for (int i = 1; i < n; ++i) std::cout << "], r.r[" << i;
	std::cout << "]); }" << std::endl;
}

inline void get_n_base(int & rln, int & rlbase_min, int & rlbase_max, const int pck_factor, const double log2_16aN, const double log2_p_2a)
{
	rln = 0;
	for (int lbase = 31; lbase >= 2; --lbase)
	{
		const int log2_base_pck = lbase * pck_factor;

		// First condition: base^n > 16 * a * N
		int ln = 4; while (double(log2_base_pck) * (1 << ln) < log2_16aN) ++ln;
		if ((rln != 0) && (rln != ln)) break;

		// Second condition: a * n * (base - 1)^2 < Prod_i(Pi) / 2
		if (ln + 2 * log2_base_pck < log2_p_2a)
		{
			if (rln == 0) { rln = ln; rlbase_max = lbase; }
			rlbase_min = lbase;
		}
	}
}

inline size_t get_s(const size_t K)
{
	int s = -1; for (size_t k = K - 1; k != 0; k /= 2) ++s;
	return size_t(1) << s;
}

inline transform * create_transformGPU(const mpz_t & N, const int32_t a, const size_t device_id)
{
	// for (size_t i = 2; i <= 8; ++i) gen_garner(i); exit(0);

	// R = base^n - 1, Q = base^n + 1 such that base^n > 16 * a * N and n is a power of two
	long e_n; const double m_n = mpz_get_d_2exp(&e_n, N);
	const double log2_16aN = std::log2(16.0 * a) + std::log2(m_n) + e_n;

	double log2_p_2a = std::log2(double(Mod::P[0])) - std::log2(2.0 * a);
	uint64_t c_min = uint64_t(-1); size_t K_min = 0; // uint64_t c_2 = 0;
	for (size_t K = 2, K_max = (e_n < 1000000) ? 3 : 8; K <= K_max; ++K)	// Mod::PSIZE
	{
		log2_p_2a += std::log2(double(Mod::P[K - 1]));
		const size_t s = get_s(K);
		int ln = 0, lbase_min = 0, lbase_max = 0; get_n_base(ln, lbase_min, lbase_max, s, log2_16aN, log2_p_2a);

		const uint64_t c = K * uint64_t(1u << ln) * uint64_t(ln);	// TODO add CRT complexity
		if (c < c_min) { c_min = c; K_min = K; }
		// if (K == 2) c_2 = c;

		// std::cout << "K = " << K << ": ln = " << ln << ", lbase_min = " << lbase_min << ", lbase_max = " << lbase_max << ", s = " << s << ", K*n*ln = " << c << std::endl;
	}
	// std::cout << "K_min = " << K_min << ", K*n*ln = " << c_min << ", " << c_min / double(c_2) << std::endl;

	const size_t prm_count = K_min, pck_factor = get_s(prm_count);

	// static size_t prm_count_check = 2;
	// const size_t prm_count = prm_count_check, pck_factor = get_s(prm_count);
	// ++prm_count_check; if (prm_count_check > 8) prm_count_check = 2;

	// const size_t prm_count = 8, pck_factor = get_s(prm_count);

	log2_p_2a = std::log2(double(Mod::P[0])) - std::log2(2.0 * a); for (size_t k = 1; k < prm_count; ++k) log2_p_2a += std::log2(double(Mod::P[k]));
	int ln = 0, lbase_min = 0, lbase_max = 0; get_n_base(ln, lbase_min, lbase_max, pck_factor, log2_16aN, log2_p_2a);
	const int lbase = lbase_min;

#if defined(QUICK_TEST)
	if (ln < 4) throw std::runtime_error("NTT size < 2^4 is not supported");
#else
	if (ln < 10) throw std::runtime_error("NTT size < 2^10 is not supported");
#endif
	if (ln > 23) throw std::runtime_error("NTT size > 2^23 is not supported");

	transform * p_transform = nullptr;

#if defined(QUICK_TEST)
	if      (ln ==  4) p_transform = new transformGPU<4>(N, device_id, lbase, prm_count, pck_factor);
	else if (ln ==  5) p_transform = new transformGPU<5>(N, device_id, lbase, prm_count, pck_factor);
	else if (ln ==  6) p_transform = new transformGPU<6>(N, device_id, lbase, prm_count, pck_factor);
	else if (ln ==  7) p_transform = new transformGPU<7>(N, device_id, lbase, prm_count, pck_factor);
	else if (ln ==  8) p_transform = new transformGPU<8>(N, device_id, lbase, prm_count, pck_factor);
	else if (ln ==  9) p_transform = new transformGPU<9>(N, device_id, lbase, prm_count, pck_factor);
#endif
	if      (ln == 10) p_transform = new transformGPU<10>(N, device_id, lbase, prm_count, pck_factor);
	else if (ln == 11) p_transform = new transformGPU<11>(N, device_id, lbase, prm_count, pck_factor);
	else if (ln == 12) p_transform = new transformGPU<12>(N, device_id, lbase, prm_count, pck_factor);
	else if (ln == 13) p_transform = new transformGPU<13>(N, device_id, lbase, prm_count, pck_factor);
	else if (ln == 14) p_transform = new transformGPU<14>(N, device_id, lbase, prm_count, pck_factor);
	else if (ln == 15) p_transform = new transformGPU<15>(N, device_id, lbase, prm_count, pck_factor);
	else if (ln == 16) p_transform = new transformGPU<16>(N, device_id, lbase, prm_count, pck_factor);
	else if (ln == 17) p_transform = new transformGPU<17>(N, device_id, lbase, prm_count, pck_factor);
	else if (ln == 18) p_transform = new transformGPU<18>(N, device_id, lbase, prm_count, pck_factor);
	else if (ln == 19) p_transform = new transformGPU<19>(N, device_id, lbase, prm_count, pck_factor);
	else if (ln == 20) p_transform = new transformGPU<20>(N, device_id, lbase, prm_count, pck_factor);
	else if (ln == 21) p_transform = new transformGPU<21>(N, device_id, lbase, prm_count, pck_factor);
	else if (ln == 22) p_transform = new transformGPU<22>(N, device_id, lbase, prm_count, pck_factor);
	else if (ln == 23) p_transform = new transformGPU<23>(N, device_id, lbase, prm_count, pck_factor);

	return p_transform;
}
