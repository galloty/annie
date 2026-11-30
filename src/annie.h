/*
Copyright 2026, Yves Gallot

annie is free source code, under the MIT license (see LICENSE). You can redistribute, use and/or modify it.
Please give feedback to the authors if improvement is realized. It is distributed in the hope that it will be useful.
*/

#pragma once

#include <cstdint>
#include <string>
#include <cstring>
#include <iomanip>
#include <cmath>
#include <atomic>
#include <thread>

#include <gmp.h>

// #define CPU_TRANSFORM	true

#include "transformGMP.h"
#if defined(CPU_TRANSFORM)
#include "transformCPU.h"
#else
#include "transformGPU.h"
#endif
#include "file.h"
#include "timer.h"

#if defined(QUICK_TEST)
#define GMP_THRESHOLD	80
#else
#define GMP_THRESHOLD	10000
#endif

class annie
{
public:
	enum class EReturn { Success, Failed, Aborted };

private:
	struct deleter { void operator()(const annie * const p) { delete p; } };

public:
	annie() {}
	virtual ~annie() {}

private:
	std::atomic_bool _quit = false;
	transform * _transform = nullptr;
	std::string _checkpoint_filename;
	int _print_range = 0, _print_i = 0;
	bool _must_clearline = false;

protected:
	bool quitting() const
	{
		const bool b = _quit.load(std::memory_order_relaxed);
		if (b) std::atomic_thread_fence(std::memory_order_acquire);
		return b;
	}

public:
	void quit()
	{
		std::atomic_thread_fence(std::memory_order_release);
		_quit.store(true, std::memory_order_relaxed);
	}

	static std::string uint64_to_string(const uint64_t u)
	{
		std::stringstream ss; ss << std::uppercase << std::hex << std::setfill('0') << std::setw(16) << u;
		return ss.str();
	}

	static size_t digits(const mpz_t & n)
	{
		const size_t sizeinbase10 = mpz_sizeinbase(n, 10);	// The result is exact or one too big
		std::string str; str.resize(sizeinbase10 + 64);
		mpz_get_str(str.data(), 10, n);
		return std::strlen(str.c_str());
	}

	static std::string mpz_to_short_string(const mpz_t & n)
	{
		const size_t sizeinbase10 = mpz_sizeinbase(n, 10);
		std::string str; str.resize(sizeinbase10 + 64);
		mpz_get_str(str.data(), 10, n);
		const size_t size = std::strlen(str.c_str());
		if (size <= 40) return str;
		return str.substr(0, 8) + "[" + std::to_string(size - 16) + " other digits]" + str.substr(size - 8, 8);
	}

	static constexpr int ilog2_32(const uint32_t n) { return (n == 0) ? -1 : (31 - __builtin_clz(n)); }

	static int B_GerbiczLi(const size_t size)
	{
		const size_t L = (size_t(2) << (ilog2_32(uint32_t(size)) / 2));
		return int((size - 1) / L) + 1;
	}

	void init_print_progress(const int i0, const int i_start)
	{
		_print_range = i0; _print_i = i_start;
		_must_clearline = false;
	}

	int print_progress(const double elapsed_time, const double display_time, const int i)
	{
		if (_print_i == i) return 1;
		const double percent = double(_print_range - i) / _print_range;
		const double mul_time = display_time / (_print_i - i); _print_i = i;
		const int dcount = std::max(int(1.0 / mul_time), 2);
		const double remaining_time = mul_time * i, expected_time = elapsed_time / percent;
		std::cout << std::setprecision(3) << percent * 100.0 << "% done, " << timer::format_time(remaining_time)
				<< "/" << timer::format_time(expected_time) << " remaining, " << mul_time * 1e3 << " ms/bit.        \r" << std::flush;
		_must_clearline = true;
		return dcount;
	}

	static void endline() { std::cout << std::endl; }
	void clearline() { if (_must_clearline) std::cout << "                                                            \r" << std::flush; }

	int _read_checkpoint(const std::string & filename, int & i, double & elapsed_time)
	{
		file checkpoint_file(filename);
		if (!checkpoint_file.exists()) return -1;

		int version = 0;
		if (!checkpoint_file.read(reinterpret_cast<char *>(&version), sizeof(version))) return -2;
		if (version != 1) return -2;
		if (!checkpoint_file.read(reinterpret_cast<char *>(&i), sizeof(i))) return -2;
		if (!checkpoint_file.read(reinterpret_cast<char *>(&elapsed_time), sizeof(elapsed_time))) return -2;
		if (!_transform->read_checkpoint(checkpoint_file)) return -2;
		if (!checkpoint_file.check_crc32()) return -2;
		return 0;
	}

	bool read_checkpoint(int & i, double & elapsed_time)
	{
		std::string checkpoint_file = _checkpoint_filename;
		int error = _read_checkpoint(checkpoint_file, i, elapsed_time);
		if (error < -1)
		{
			std::ostringstream ss; ss << "Error: " << checkpoint_file << ": invalid checkpoint." << std::endl;
			std::cerr << ss.str();
		}
		checkpoint_file += ".old";
		if (error < 0)
		{
			error = _read_checkpoint(checkpoint_file, i, elapsed_time);
			if (error < -1)
			{
				std::ostringstream ss; ss << "Error: " << checkpoint_file << ": invalid checkpoint." << std::endl;
				std::cerr << ss.str();
			}
		}
		return (error == 0);
	}

	void save_checkpoint(const int i, const double elapsed_time) const
	{
		if (!_transform->has_checkpoint()) return;

		const std::string checkpoint_file = _checkpoint_filename, old_checkpoint_file = checkpoint_file + ".old", new_checkpoint_file = checkpoint_file + ".new";

		{
			file checkpoint_file(new_checkpoint_file, "wb", false);
			int version = 1;
			if (!checkpoint_file.write(reinterpret_cast<const char *>(&version), sizeof(version))) return;
			if (!checkpoint_file.write(reinterpret_cast<const char *>(&i), sizeof(i))) return;
			if (!checkpoint_file.write(reinterpret_cast<const char *>(&elapsed_time), sizeof(elapsed_time))) return;
			_transform->save_checkpoint(checkpoint_file);
			checkpoint_file.write_crc32();
		}

		std::remove(old_checkpoint_file.c_str());

		struct stat s;
		if ((stat(checkpoint_file.c_str(), &s) == 0) && (std::rename(checkpoint_file.c_str(), old_checkpoint_file.c_str()) != 0))	// file exists and cannot rename it
		{
			std::cerr << "Error: cannot save checkpoint." << std::endl;
		}

		if (std::rename(new_checkpoint_file.c_str(), checkpoint_file.c_str()) != 0)
		{
			std::cerr << "Error: cannot save checkpoint." << std::endl;
		}
	}

	void clear_checkpoints() const
	{
		const std::string checkpoint_file = _checkpoint_filename;
		std::remove(checkpoint_file.c_str());
		std::remove(std::string(checkpoint_file + ".old").c_str());
	}

	static void print(const std::string & str)
	{
		std::ofstream log_file("annie.log", std::ofstream::app); 
		log_file << str;
		log_file.close();
		std::cout << str;
	}

	static void result(const std::string & str)
	{
		std::ofstream res_file("results.txt", std::ofstream::app); 
		res_file << str;
		res_file.close();
		std::ostringstream ss; ss << str << std::endl;
		print(ss.str());
	}

public:
	EReturn check(const mpz_t & n, const std::string & expression, const bool isEuler, const int a_ref, const size_t device, const bool verbose = true)
	{
		const size_t nsize = digits(n);
		const std::string ns = (expression.size() <= 40) ? expression : mpz_to_short_string(n);

		if (nsize <= 15)
		{
			const int r = mpz_probab_prime_p(n, 20);
			if (r != 0)
			{
				const char * const prp = (r == 1) ? "a probable " : "";
				std::ostringstream ss; ss << ns << " is " << prp << "prime." << std::endl;
				result(ss.str());
			}
			else if (verbose)
			{
				std::ostringstream ss; ss << ns << " is composite." << std::endl;
				result(ss.str());
			}
			return EReturn::Success;
		}

		if (mpz_even_p(n) != 0)
		{
			if (verbose)
			{
				std::ostringstream ss; ss << ns << " is even." << std::endl;
				result(ss.str());
			}
			return EReturn::Success;
		}

		int32_t a = 2;
		if (isEuler)
		{
			while (mpz_si_kronecker(a, n) != -1) { ++a; const int32_t s = std::lround(std::sqrt(double(a))); if (s * s == a) ++a; }
		}
		else if (a_ref != 0) a = a_ref;

		if (verbose)
		{
			std::ostringstream ss; ss << "Running " << (isEuler ? "Euler" : "Fermat");
			ss << " probable primality test of " << ns << " to base " << a << " [" << nsize << " digits]" << std::endl;
			print(ss.str());
		}

		transform * const p_transform = (nsize < GMP_THRESHOLD) ? dynamic_cast<transform *>(new transformGMP(n, a)) :
#if defined(CPU_TRANSFORM)
			new transformCPU(n, a);
#else
			create_transformGPU(n, a, device);
#endif
		if (p_transform->init_failed())
		{
			if (verbose)
			{
				mpz_t f; mpz_init(f);
				p_transform->get_factor(f);
				std::string str; str.resize(mpz_sizeinbase(f, 10) + 64);
				mpz_get_str(str.data(), 10, f);
				mpz_clear(f);
				std::ostringstream ss; ss << str << " divides " << ns << "." << std::endl;
				result(ss.str());
			}
			delete _transform;
			return EReturn::Success;
		}
		if (verbose) print(p_transform->get_info());

		_transform = p_transform;

		long exp; const double d = mpz_get_d_2exp(&exp, n);
		const uint64_t hash = uint64_t(d * (uint64_t(1) << 52)) * nsize + mpz_getlimbn(n, 0);
		std::ostringstream ss; ss << "a_" << uint64_to_string(hash) << ".chk";
		_checkpoint_filename = ss.str();

		mpz_t exponent; mpz_init(exponent);
		mpz_set(exponent, n); mpz_sub_ui(exponent, exponent, 1);
		if (isEuler) mpz_fdiv_q_2exp(exponent, exponent, 1);

		const int B_GL = B_GerbiczLi(mpz_sizeinbase(exponent, 2));

		int ri = 0; double restored_time = 0;
		const bool found = read_checkpoint(ri, restored_time);
		if (!found)
		{
			ri = 0; restored_time = 0;
			p_transform->set1();
			p_transform->copy(transform::Reg1, transform::Reg0);	// d(t)
		}
		else
		{
			std::ostringstream ss; ss << "Resuming from a checkpoint." << std::endl;
			print(ss.str());
		}

		watch chrono(found ? restored_time : 0);
		const int i0 = int(mpz_sizeinbase(exponent, 2)) - 1;
		const int i_start = found ? ri : i0;
		init_print_progress(i0, i_start);
		int dcount = 100;
		
		for (int i = i_start; i >= 0; --i)
		{
			if (quitting())
			{
				save_checkpoint(i, chrono.get_elapsed_time());
				endline();
				return EReturn::Aborted;
			}

			if (i % dcount == 0)
			{
				const double elapsed_time = chrono.get_elapsed_time(), displayTime = chrono.get_display_time();
				if (displayTime >= 10) { dcount = print_progress(elapsed_time, displayTime, i); chrono.reset_display_time(); }
				if (chrono.get_record_time() > 600) { save_checkpoint(i, chrono.get_elapsed_time()); chrono.reset_record_time(); }
			}

			p_transform->square_mul((mpz_tstbit(exponent, mp_bitcnt_t(i)) != 0) ? a : 1);

			if ((i % B_GL == 0) && (i / B_GL != 0))
			{
				p_transform->mul(transform::Reg1, transform::Reg0);	// d(t)
			}
		}

		// d(t + 1) = d(t) * result
		p_transform->copy(transform::Reg2, transform::Reg0);
		p_transform->mul(transform::Reg2, transform::Reg1);

		mpz_t t; mpz_init(t); p_transform->get(t, transform::Reg0);

		if (isEuler)
		{
			// result ?= -1
			mpz_add_ui(t, t, 1); if (mpz_cmp(t, n) >= 0) mpz_sub(t, t, n);

			// a^(n - 1) mod n
			p_transform->square_mul(1);
		}
		else
		{
			// result ?= 1
			mpz_sub_ui(t, t, 1);
		}
		const bool is_prp = (mpz_sgn(t) == 0);

		// 64-bit residue 
		p_transform->get(t, transform::Reg0);
		const uint64_t res64 = (mpz_size(t) != 0) ? uint64_t(mpz_getlimbn(t, 0)) : uint64_t(0);

		mpz_t res; mpz_init_set_ui(res, 0);
		while (mpz_sgn(exponent) != 0)
		{
			mpz_mod_2exp(t, exponent, mp_bitcnt_t(B_GL));
			mpz_add(res, res, t);
			mpz_div_2exp(exponent, exponent, mp_bitcnt_t(B_GL));
		}
		mpz_clears(t, exponent, nullptr);

		const int res_size = int(mpz_sizeinbase(res, 2));

		// a^{res - 2^B}
		p_transform->set1();
		for (int i = res_size - 1; i >= B_GL; --i)
		{
			if (quitting()) { mpz_clear(res); endline(); return EReturn::Aborted; }
			p_transform->square_mul((mpz_tstbit(res, mp_bitcnt_t(i)) != 0) ? a : 1);
		}

		// a^{res - 2^B} * d(t)
		p_transform->mul(transform::Reg0, transform::Reg1);

		// (a^{res - 2^B} * d(t))^2^B = a^res * d(t)^{2^B}
		for (int i = B_GL - 1; i >= 0; --i)
		{
			if (quitting()) { mpz_clear(res); endline(); return EReturn::Aborted; }
			p_transform->square_mul(((i < res_size) && (mpz_tstbit(res, mp_bitcnt_t(i)) != 0)) ? a : 1);
		}

		mpz_clear(res);

		// d(t)^{2^B} * a^res ?= d(t + 1)
		mpz_t r1, r2; mpz_inits(r1, r2, nullptr);
		p_transform->get(r1, transform::Reg0);
		p_transform->get(r2, transform::Reg2);
		const bool success = (mpz_cmp(r1, r2) == 0);
		mpz_clears(r1, r2, nullptr);

		delete _transform;
		_transform = nullptr;

		const double elapsed_time = chrono.get_elapsed_time();
		clearline();

		if (success)
		{
			if (is_prp)
			{
				std::ostringstream ss; ss << ns << " is a " << (isEuler ? "Euler" : "Fermat");
				ss << " probable prime, a = " << a << ", time = " << timer::format_time(elapsed_time) << "." << std::endl;
				result(ss.str());
			}
			else if (verbose)
			{
				std::ostringstream ss; ss << ns << " is composite, res64 = " << uint64_to_string(res64) << ", a = " << a
					<< ", time = " << timer::format_time(elapsed_time) << "." << std::endl;
				result(ss.str());
			}
		}

		clear_checkpoints();
		return success ? EReturn::Success : EReturn::Failed;
	}

	void bench(const size_t device)
	{
		mpz_t n, exponent, res, r1, r2; mpz_inits(n, exponent, res, r1, r2, nullptr);
		mpz_ui_pow_ui(exponent, 6, 50);
		const int B_GL = B_GerbiczLi(mpz_sizeinbase(exponent, 2));

		mpz_t e, t; mpz_inits(e, t, nullptr);
		mpz_set(e, exponent); mpz_set_ui(res, 0);
		while (mpz_sgn(e) != 0)
		{
			mpz_mod_2exp(t, e, mp_bitcnt_t(B_GL));
			mpz_add(res, res, t);
			mpz_div_2exp(e, e, mp_bitcnt_t(B_GL));
		}
		mpz_clears(e, t, nullptr);

		static const std::array<mp_bitcnt_t, 15> e_n = { 33216, 66434, 166092, 249140, 332190, 664382, 1660962, 2491443,
			3321924, 6643854, 16609638, 24914458, 33219278, 66438558, 166096400 };

		bool first = true, even = true;
		for (const mp_bitcnt_t e : e_n)
		{
			mpz_set_ui(n, 3); mpz_mul_2exp(n, n, e);
			if (even) mpz_add_ui(n, n, 1); else mpz_sub_ui(n, n, 1);

			transform * const p_transform =
#if defined(CPU_TRANSFORM)
				new transformCPU(n, 3);
#else
				create_transformGPU(n, 3, device);
#endif

			if (first)
			{
				std::cout << p_transform->get_type() << std::endl << std::endl;
				first = false;
			}

			std::cout << "3*2^" << e << " " << (even ? "+" : "-") << " 1, " << mpz_sizeinbase(n, 10) << " digits, " << p_transform->get_info_short() << ", ";
			even = !even;

			_transform = (transform *)(p_transform);

			p_transform->set1();
			p_transform->copy(transform::Reg1, transform::Reg0);

			for (int i = int(mpz_sizeinbase(exponent, 2)) - 1; i >= 0; --i)
			{
				p_transform->square_mul((mpz_tstbit(exponent, mp_bitcnt_t(i)) != 0) ? 3 : 1);

				if ((i % B_GL == 0) && (i / B_GL != 0))
				{
					p_transform->mul(transform::Reg1, transform::Reg0);
				}
			}

			p_transform->copy(transform::Reg2, transform::Reg0);
			p_transform->mul(transform::Reg2, transform::Reg1);

			p_transform->square_mul(1);

			const int res_size = int(mpz_sizeinbase(res, 2));

			p_transform->set1();
			for (int i = res_size - 1; i >= B_GL; --i)
			{
				p_transform->square_mul((mpz_tstbit(res, mp_bitcnt_t(i)) != 0) ? 3 : 1);
			}

			p_transform->mul(transform::Reg0, transform::Reg1);

			for (int i = B_GL - 1; i >= 0; --i)
			{
				p_transform->square_mul(((i < res_size) && (mpz_tstbit(res, mp_bitcnt_t(i)) != 0)) ? 3 : 1);
			}

			p_transform->get(r1, transform::Reg0);
			p_transform->get(r2, transform::Reg2);

			if (mpz_cmp(r1, r2) != 0)
			{
				std::cout << ": test failed!" << std::endl;
				delete _transform;
				break;
			}
	
			static std::atomic_bool _break;

			std::atomic_thread_fence(std::memory_order_release);
			_break.store(false, std::memory_order_relaxed);

			std::thread delay([=]()
			{
				std::atomic_thread_fence(std::memory_order_release);
				std::this_thread::sleep_for(std::chrono::seconds(10));
				_break.store(true, std::memory_order_relaxed);
			}); delay.detach();

			watch chrono(0);
			size_t i = 1;
			while (!_break.load(std::memory_order_relaxed))
			{
				p_transform->square_mul((i % 2 != 0) ? 3 : 1);
				++i;
				if (quitting())
				{
					std::cout << ": aborted." << std::endl;
					break;
				}
			}
			std::atomic_thread_fence(std::memory_order_acquire);

			if (!quitting())
			{
				p_transform->copy(transform::Reg2, transform::Reg0);	// synchro

				const double mul_time = chrono.get_elapsed_time() / i, estimated_time = mul_time * mpz_sizeinbase(n, 2);
				std::cout << timer::format_time(estimated_time) << std::setprecision(3) << ", " << mul_time * 1e3 << " ms/bit, ";
				std::cout << p_transform->get_cache_size() << ", " << p_transform->get_data_size() << "." << std::endl;
			}

			delete _transform;
			if (quitting()) break;
		}

		mpz_clears(n, exponent, res, r1, r2, nullptr);
	}
};
