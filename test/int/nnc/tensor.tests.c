#include "ccv.h"
#include "case.h"
#include "ccv_case.h"
#include "ccv_nnc_case.h"
#include "nnc/ccv_nnc.h"
#include "nnc/ccv_nnc_easy.h"
#include "3rdparty/sqlite3/sqlite3.h"
#include "3rdparty/dsfmt/dSFMT.h"
#ifdef HAVE_MPS
#include "nnc/mps/ccv_nnc_mps.h"
#include <pthread.h>
#include <unistd.h>
#endif

TEST_SETUP()
{
	ccv_nnc_init();
}

TEST_CASE("tensor persistence, to / from GPU")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_DATA_TRANSFER_FORWARD, CCV_NNC_BACKEND_MPS) || ccv_nnc_cmd_ok(CCV_NNC_DATA_TRANSFER_FORWARD, CCV_NNC_BACKEND_GPU_REF));
	sqlite3* handle;
	sqlite3_open("tensors_g.sqlite3", &handle);
	ccv_nnc_tensor_t* const tensor = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 10, 20, 30), 0);
	ccv_nnc_tensor_t* const tensorG = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 10, 20, 30), 0);
	int i;
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 1);
	for (i = 0; i < 10 * 20 * 30; i++)
		tensor->data.f32[i] = dsfmt_genrand_open_close(&dsfmt) * 2 - 1;
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(tensor), TENSOR_LIST(tensorG), 0);
	ccv_nnc_tensor_write(tensorG, handle, "x", 0);
	sqlite3_close(handle);
	handle = 0;
	sqlite3_open("tensors_g.sqlite3", &handle);
	ccv_nnc_tensor_t* tensor1 = 0;
	ccv_nnc_tensor_read(handle, "x", 0, 0, 0, &tensor1);
	ccv_nnc_tensor_t* tensor2 = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 10), 0);
	ccv_nnc_tensor_read(handle, "x", 0, 0, 0, &tensor2);
	sqlite3_close(handle);
	ccv_nnc_tensor_t* const tensor1c = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 10, 20, 30), 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(tensor1), TENSOR_LIST(tensor1c), 0);
	REQUIRE_TENSOR_EQ(tensor1c, tensor, "the first tensor should equal to the second");
	REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, tensor2->data.f32, tensor->data.f32, 10, 1e-5, "the first 10 element should be equal");
	REQUIRE(ccv_nnc_tensor_nd(tensor2->info.dim) == 1, "should be 1-d tensor");
	REQUIRE_EQ(tensor2->info.dim[0], 10, "should be 1-d tensor with 10-element");
	ccv_nnc_tensor_free(tensor1);
	ccv_nnc_tensor_free(tensor1c);
	ccv_nnc_tensor_free(tensor2);
	ccv_nnc_tensor_free(tensor);
	ccv_nnc_tensor_free(tensorG);
}

TEST_CASE("tensor mapped from file")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_DATA_TRANSFER_FORWARD, CCV_NNC_BACKEND_MPS) || ccv_nnc_cmd_ok(CCV_NNC_DATA_TRANSFER_FORWARD, CCV_NNC_BACKEND_GPU_REF));
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_ADD_FORWARD, CCV_NNC_BACKEND_GPU_CUDNN) || ccv_nnc_cmd_ok(CCV_NNC_ADD_FORWARD, CCV_NNC_BACKEND_MPS));
	FILE* w = fopen("tensor.bin", "w+");
	float* w_a = (float*)ccmalloc(sizeof(float) * 4096 * 5);
	int i;
	for (i = 0; i < 4096 * 5; i++)
		w_a[i] = (float)(i + 1);
	fwrite(w_a, 1, sizeof(float) * 4096 * 5, w);
	fclose(w);
	ccfree(w_a);
	ccv_nnc_tensor_t* one = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 1), 0);
	one->data.f32[0] = 1;
	ccv_nnc_tensor_t* one_gpu = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 1), 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(one), TENSOR_LIST(one_gpu), 0);
	ccv_nnc_tensor_t* tensor_a = ccv_nnc_tensor_new_from_file(GPU_TENSOR_NHWC(000, 32F, 5), "tensor.bin", 0, 0);
	ccv_nnc_tensor_t* a_result = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 5), 0);
	ccv_nnc_cmd_exec(CMD_ADD_FORWARD(0.5, 0.2), ccv_nnc_no_hint, 0, TENSOR_LIST(tensor_a, one_gpu), TENSOR_LIST(a_result), 0);
	float a[] = {1 * 0.5 + 0.2, 2 * 0.5 + 0.2, 3 * 0.5 + 0.2, 4 * 0.5 + 0.2, 5 * 0.5 + 0.2};
	ccv_nnc_tensor_t* tensor_b = ccv_nnc_tensor_new_from_file(GPU_TENSOR_NHWC(000, 32F, 4), "tensor.bin", (4096 * 4 * 4), 0);
	ccv_nnc_tensor_t* b_result = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 4), 0);
	ccv_nnc_cmd_exec(CMD_ADD_FORWARD(1, 1), ccv_nnc_no_hint, 0, TENSOR_LIST(tensor_b, one_gpu), TENSOR_LIST(b_result), 0);
	float b[] = {4096 * 4 + 1 + 1, 4096 * 4 + 2 + 1, 4096 * 4 + 3 + 1, 4096 * 4 + 4 + 1};
	ccv_nnc_tensor_t* at = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 5), 0);
	ccv_nnc_tensor_t* bt = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 4), 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(a_result, b_result), TENSOR_LIST(at, bt), 0);
	REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, at->data.f32, a, 5, 1e-5, "the first 5 element should be equal");
	REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, bt->data.f32, b, 4, 1e-5, "the first 4 element should be equal");
	ccv_nnc_tensor_free(tensor_a);
	ccv_nnc_tensor_free(tensor_b);
	ccv_nnc_tensor_free(one);
	ccv_nnc_tensor_free(one_gpu);
	ccv_nnc_tensor_free(a_result);
	ccv_nnc_tensor_free(at);
	ccv_nnc_tensor_free(b_result);
	ccv_nnc_tensor_free(bt);
}

#ifdef HAVE_MPS
TEST_CASE("Metal tensors read from a file for each use keep their values until the GPU used them")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_ADD_FORWARD, CCV_NNC_BACKEND_MPS));
	// More weights than are kept in memory at once, each large enough not to be mapped, except the
	// first, and the last one ends with the file, short of a page.
	enum { COUNT = 24, ROWS = 4096, COLUMNS = 256, ROUNDS = 6 };
	const size_t size = sizeof(float) * ROWS * COLUMNS;
	float* const values = (float*)ccmalloc(size);
	const int watermark = ccv_nnc_mps_queue_watermark();
	int i, j, k;
	FILE* file = fopen("tensor-on-demand.bin", "w+");
	for (i = 0; i < COUNT; i++)
	{
		for (j = 0; j < ROWS * COLUMNS; j++)
			values[j] = (float)((i * 131 + j * 7) % 8191);
		fwrite(values, 1, i == COUNT - 1 ? size - 4096 : size, file);
	}
	fclose(file);
	ccv_nnc_tensor_t* weights[COUNT];
	ccv_nnc_tensor_t* results[COUNT];
	for (i = 0; i < COUNT; i++)
	{
		weights[i] = ccv_nnc_tensor_new_from_file(GPU_TENSOR_NHWC(000, 32F, i == 0 ? 16 : ROWS, COLUMNS), "tensor-on-demand.bin", size * i, CCV_NNC_TENSOR_MEMORY_MAP_ON_DEMAND);
		results[i] = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, i == 0 ? 16 : ROWS, COLUMNS), 0);
	}
	ccv_nnc_stream_context_t* const stream = ccv_nnc_stream_context_new(CCV_STREAM_CONTEXT_GPU);
	ccv_nnc_tensor_t* const cpu = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, ROWS, COLUMNS), 0);
	ccv_nnc_tensor_t* const cpu0 = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 16, COLUMNS), 0);
	const int watermarks[] = { 1, 8, 1024 };
	for (k = 0; k < ROUNDS; k++)
	{
		// At the highest watermark one command buffer holds more weights than fit in memory.
		ccv_nnc_mps_set_queue_watermark(watermarks[k % 3]);
		if (k == ROUNDS / 2)
		{
			// The same file with other values: what was read ahead of it no longer counts.
			file = fopen("tensor-on-demand.bin", "r+");
			for (i = 0; i < COUNT; i++)
			{
				for (j = 0; j < ROWS * COLUMNS; j++)
					values[j] = (float)((i * 131 + j * 7) % 8191 + 1);
				fwrite(values, 1, i == COUNT - 1 ? size - 4096 : size, file);
			}
			fclose(file);
		}
		const int added = k >= ROUNDS / 2;
		const uint64_t buffer_count = ccv_nnc_mps_read_pool_buffer_count();
		// The order changes in the last round, so that what was read ahead is wrong.
		for (i = 0; i < COUNT; i++)
		{
			const int n = k == ROUNDS - 1 ? (i * 5) % COUNT : i;
			ccv_nnc_cmd_exec(CMD_ADD_FORWARD(2, 1), ccv_nnc_no_hint, 0, TENSOR_LIST(weights[n], weights[n]), TENSOR_LIST(results[n]), stream);
		}
		ccv_nnc_stream_context_wait(stream);
		// Both inputs of every weight but the first. A command buffer that isn't committed can hold
		// all the memory, and then the rest is mapped.
		const int pooled = (int)(ccv_nnc_mps_read_pool_buffer_count() - buffer_count);
		if (watermarks[k % 3] == 1)
			{ REQUIRE_EQ(pooled, 2 * (COUNT - 1), "every weight should be read into reused memory in round %d", k); }
		else
			{ REQUIRE(pooled > 0, "weights should be read into reused memory in round %d", k); }
		int mismatches = 0;
		for (i = 0; i < COUNT; i++)
		{
			ccv_nnc_tensor_t* const result = i == 0 ? cpu0 : cpu;
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(results[i]), TENSOR_LIST(result), 0);
			const int count = i == 0 ? 16 * COLUMNS : (i == COUNT - 1 ? ROWS * COLUMNS - 1024 : ROWS * COLUMNS);
			for (j = 0; j < count; j++)
				mismatches += result->data.f32[j] != 3 * (float)((i * 131 + j * 7) % 8191 + added);
		}
		REQUIRE_EQ(mismatches, 0, "every weight should have the values of its file in round %d", k);
	}
	ccv_nnc_mps_set_queue_watermark(watermark);
	for (i = 0; i < COUNT; i++)
	{
		ccv_nnc_tensor_free(weights[i]);
		ccv_nnc_tensor_free(results[i]);
	}
	ccv_nnc_tensor_free(cpu);
	ccv_nnc_tensor_free(cpu0);
	ccv_nnc_stream_context_free(stream);
	ccfree(values);
	remove("tensor-on-demand.bin");
}

static void _write_on_demand_weights(const char* const filename, const int count, const size_t size)
{
	float* const values = (float*)ccmalloc(size);
	FILE* const file = fopen(filename, "w+");
	int i;
	size_t j;
	for (i = 0; i < count; i++)
	{
		for (j = 0; j < size / sizeof(float); j++)
			values[j] = (float)((i * 131 + j * 7) % 8191);
		fwrite(values, 1, size, file);
	}
	fclose(file);
	ccfree(values);
}

// How many values of 3 * weight, computed on the GPU, are wrong. Those from valid on should be 0.
static int _on_demand_weight_mismatches(const ccv_nnc_tensor_t* const weight, const int i, const size_t valid, ccv_nnc_stream_context_t* const stream)
{
	ccv_nnc_tensor_param_t params = weight->info;
	ccv_nnc_tensor_t* const result = ccv_nnc_tensor_new(0, params, 0);
	params.type = CCV_TENSOR_CPU_MEMORY;
	ccv_nnc_tensor_t* const cpu = ccv_nnc_tensor_new(0, params, 0);
	ccv_nnc_cmd_exec(CMD_ADD_FORWARD(2, 1), ccv_nnc_no_hint, 0, TENSOR_LIST((ccv_nnc_tensor_t*)weight, (ccv_nnc_tensor_t*)weight), TENSOR_LIST(result), stream);
	if (stream)
		ccv_nnc_stream_context_wait(stream);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(result), TENSOR_LIST(cpu), 0);
	int mismatches = 0;
	const size_t count = ccv_nnc_tensor_count(params);
	size_t j;
	for (j = 0; j < count; j++)
		mismatches += cpu->data.f32[j] != (j < valid ? 3 * (float)((i * 131 + j * 7) % 8191) : 0);
	ccv_nnc_tensor_free(result);
	ccv_nnc_tensor_free(cpu);
	return mismatches;
}

TEST_CASE("memory for Metal tensors read for each use is given back and takes a file that ends early")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_ADD_FORWARD, CCV_NNC_BACKEND_MPS));
	enum { COUNT = 6, ROWS = 4096, COLUMNS = 256 };
	const size_t size = sizeof(float) * ROWS * COLUMNS;
	const char* const filename = "tensor-on-demand-sizes.bin";
	_write_on_demand_weights(filename, COUNT, size);
	ccv_nnc_tensor_t* weights[COUNT];
	int i, round;
	for (i = 0; i < COUNT; i++)
		weights[i] = ccv_nnc_tensor_new_from_file(GPU_TENSOR_NHWC(000, 32F, ROWS, COLUMNS), filename, size * i, CCV_NNC_TENSOR_MEMORY_MAP_ON_DEMAND);
	for (round = 0; round < 3; round++)
	{
		for (i = 0; i < COUNT; i++)
		{
			const uint64_t buffer_count = ccv_nnc_mps_read_pool_buffer_count();
			REQUIRE_EQ(_on_demand_weight_mismatches(weights[i], i, ROWS * COLUMNS, 0), 0, "weight %d should have the values of its file in round %d", i, round);
			REQUIRE_EQ((int)(ccv_nnc_mps_read_pool_buffer_count() - buffer_count), 2, "weight %d should be read into reused memory in round %d", i, round);
		}
		REQUIRE(ccv_nnc_mps_read_pool_memory_size() > 0, "the memory should be kept between uses");
		// Around the time it is given back in the first rounds, well after it in the last.
		usleep(round == 0 ? 200000 : (round == 1 ? 205000 : 1000000));
	}
	REQUIRE_EQ((int)(ccv_nnc_mps_read_pool_memory_size() >> 20), 0, "the memory should be given back when it isn't used");
	// The last weight lacks less than a page, which reads as zeros, also when it was read ahead.
	for (i = 0; i < COUNT - 1; i++)
		REQUIRE_EQ(_on_demand_weight_mismatches(weights[i], i, ROWS * COLUMNS, 0), 0, "weight %d should have the values of its file", i);
	truncate(filename, size * COUNT - 4096);
	uint64_t buffer_count = ccv_nnc_mps_read_pool_buffer_count();
	REQUIRE_EQ(_on_demand_weight_mismatches(weights[COUNT - 1], COUNT - 1, ROWS * COLUMNS - 1024, 0), 0, "what the file lacks should be zeros");
	REQUIRE_EQ((int)(ccv_nnc_mps_read_pool_buffer_count() - buffer_count), 2, "a weight that ends with the file should be read into reused memory");
	for (i = 0; i < COUNT; i++)
		ccv_nnc_tensor_free(weights[i]);
	// 136 MiB is more than the memory for one weight, so it is mapped.
	_write_on_demand_weights(filename, 1, sizeof(float) * 34816 * 1024);
	ccv_nnc_tensor_t* const large = ccv_nnc_tensor_new_from_file(GPU_TENSOR_NHWC(000, 32F, 34816, 1024), filename, 0, CCV_NNC_TENSOR_MEMORY_MAP_ON_DEMAND);
	buffer_count = ccv_nnc_mps_read_pool_buffer_count();
	REQUIRE_EQ(_on_demand_weight_mismatches(large, 0, 34816 * 1024, 0), 0, "a large weight should have the values of its file");
	REQUIRE_EQ((int)(ccv_nnc_mps_read_pool_buffer_count() - buffer_count), 0, "a large weight should be mapped");
	ccv_nnc_tensor_free(large);
	remove(filename);
}

enum { ON_DEMAND_THREAD_WEIGHTS = 12, ON_DEMAND_THREAD_ROUNDS = 8 };

typedef struct {
	ccv_nnc_tensor_t** weights;
	int step;
	int mismatches;
} on_demand_thread_t;

static void* _use_on_demand_weights(void* const context)
{
	on_demand_thread_t* const thread = (on_demand_thread_t*)context;
	ccv_nnc_stream_context_t* const stream = ccv_nnc_stream_context_new(CCV_STREAM_CONTEXT_GPU);
	int i;
	for (i = 0; i < ON_DEMAND_THREAD_WEIGHTS * ON_DEMAND_THREAD_ROUNDS; i++)
	{
		const int n = (i * thread->step) % ON_DEMAND_THREAD_WEIGHTS;
		thread->mismatches += _on_demand_weight_mismatches(thread->weights[n], n, 4096 * 256, stream);
	}
	ccv_nnc_stream_context_free(stream);
	return 0;
}

TEST_CASE("Metal tensors read from a file for each use can be used by two threads")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_ADD_FORWARD, CCV_NNC_BACKEND_MPS));
	const char* const filename = "tensor-on-demand-threads.bin";
	const size_t size = sizeof(float) * 4096 * 256;
	_write_on_demand_weights(filename, ON_DEMAND_THREAD_WEIGHTS, size);
	ccv_nnc_tensor_t* weights[ON_DEMAND_THREAD_WEIGHTS];
	int i;
	for (i = 0; i < ON_DEMAND_THREAD_WEIGHTS; i++)
		weights[i] = ccv_nnc_tensor_new_from_file(GPU_TENSOR_NHWC(000, 32F, 4096, 256), filename, size * i, CCV_NNC_TENSOR_MEMORY_MAP_ON_DEMAND);
	const uint64_t buffer_count = ccv_nnc_mps_read_pool_buffer_count();
	// In the same order they often want the same weight at once, in another one they evict each
	// other's.
	on_demand_thread_t threads[] = {
		{ .weights = weights, .step = 1 }, { .weights = weights, .step = 1 }, { .weights = weights, .step = 5 },
	};
	pthread_t handles[3];
	for (i = 0; i < 3; i++)
		pthread_create(&handles[i], 0, _use_on_demand_weights, &threads[i]);
	for (i = 0; i < 3; i++)
		pthread_join(handles[i], 0);
	for (i = 0; i < 3; i++)
		{ REQUIRE_EQ(threads[i].mismatches, 0, "every weight should have the values of its file on thread %d", i); }
	REQUIRE(ccv_nnc_mps_read_pool_buffer_count() > buffer_count, "weights should be read into reused memory");
	for (i = 0; i < ON_DEMAND_THREAD_WEIGHTS; i++)
		ccv_nnc_tensor_free(weights[i]);
	remove(filename);
}
#endif

TEST_CASE("Metal tensors share an eager whole-file mapping")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_DATA_TRANSFER_FORWARD, CCV_NNC_BACKEND_MPS));
	REQUIRE_EQ(CCV_NNC_TENSOR_MEMORY_MAP_EAGER, 0, "eager mapping should be the default file-loading mode");
	FILE* const file = fopen("tensor-whole-file.bin", "w+");
	float* const values = (float*)ccmalloc(sizeof(float) * 4096 * 5);
	int i;
	for (i = 0; i < 4096 * 5; i++)
		values[i] = (float)(i + 1);
	fwrite(values, 1, sizeof(float) * 4096 * 5, file);
	fclose(file);
	ccfree(values);
	ccv_nnc_tensor_t* const tensor_a = ccv_nnc_tensor_new_from_file(GPU_TENSOR_NHWC(000, 32F, 5), "tensor-whole-file.bin", 0, CCV_NNC_TENSOR_MEMORY_MAP_WHOLE_FILE);
	ccv_nnc_tensor_t* const tensor_b = ccv_nnc_tensor_new_from_file(GPU_TENSOR_NHWC(000, 32F, 4), "tensor-whole-file.bin", 4096 * 4 * 4, CCV_NNC_TENSOR_MEMORY_MAP_WHOLE_FILE);
	remove("tensor-whole-file.bin");
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 5), 0);
	ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 4), 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(tensor_a, tensor_b), TENSOR_LIST(a, b), 0);
	const float expected_a[] = {1, 2, 3, 4, 5};
	const float expected_b[] = {4096 * 4 + 1, 4096 * 4 + 2, 4096 * 4 + 3, 4096 * 4 + 4};
	REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, a->data.f32, expected_a, 5, 1e-5, "the first whole-file tensor should match its file range");
	REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, b->data.f32, expected_b, 4, 1e-5, "the second whole-file tensor should match its file range");
	ccv_nnc_tensor_free(tensor_a);
	ccv_nnc_tensor_free(a);
	ccv_nnc_tensor_t* const b_again = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 4), 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(tensor_b), TENSOR_LIST(b_again), 0);
	REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, b_again->data.f32, expected_b, 4, 1e-5, "each whole-file tensor should retain the mapping independently");
	ccv_nnc_tensor_free(tensor_b);
	ccv_nnc_tensor_free(b);
	ccv_nnc_tensor_free(b_again);
}

TEST_CASE("Metal whole-file mapping size limit falls back outside the shared prefix")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_DATA_TRANSFER_FORWARD, CCV_NNC_BACKEND_MPS));
	FILE* const file = fopen("tensor-whole-file-limit.bin", "w+");
	float* const values = (float*)ccmalloc(sizeof(float) * 4096 * 5);
	int i;
	for (i = 0; i < 4096 * 5; i++)
		values[i] = (float)(i + 1);
	fwrite(values, 1, sizeof(float) * 4096 * 5, file);
	fclose(file);
	ccfree(values);
	ccv_nnc_set_whole_file_mapping_size_limit(4096);
	ccv_nnc_tensor_t* const tensor_a = ccv_nnc_tensor_new_from_file(GPU_TENSOR_NHWC(000, 32F, 5), "tensor-whole-file-limit.bin", 0, CCV_NNC_TENSOR_MEMORY_MAP_WHOLE_FILE);
	ccv_nnc_tensor_t* const tensor_b = ccv_nnc_tensor_new_from_file(GPU_TENSOR_NHWC(000, 32F, 4), "tensor-whole-file-limit.bin", 4096 * 4 * 4, CCV_NNC_TENSOR_MEMORY_MAP_WHOLE_FILE);
	ccv_nnc_set_whole_file_mapping_size_limit(0);
	remove("tensor-whole-file-limit.bin");
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 5), 0);
	ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 4), 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(tensor_a, tensor_b), TENSOR_LIST(a, b), 0);
	const float expected_a[] = {1, 2, 3, 4, 5};
	const float expected_b[] = {4096 * 4 + 1, 4096 * 4 + 2, 4096 * 4 + 3, 4096 * 4 + 4};
	REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, a->data.f32, expected_a, 5, 1e-5, "the tensor within the shared prefix should match its file range");
	REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, b->data.f32, expected_b, 4, 1e-5, "the tensor outside the shared prefix should fall back to its own mapping");
	ccv_nnc_tensor_free(tensor_a);
	ccv_nnc_tensor_free(tensor_b);
	ccv_nnc_tensor_free(a);
	ccv_nnc_tensor_free(b);
}

TEST_CASE("Metal whole-file mapping pins outlive one owner and can be pinned again")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_DATA_TRANSFER_FORWARD, CCV_NNC_BACKEND_MPS));
#ifdef HAVE_MPS
	FILE* const file = fopen("tensor-whole-file-pin.bin", "w+");
	float* const values = (float*)ccmalloc(sizeof(float) * 4096 * 5);
	int i;
	for (i = 0; i < 4096 * 5; i++)
		values[i] = (float)(i + 1);
	fwrite(values, 1, sizeof(float) * 4096 * 5, file);
	fclose(file);
	ccfree(values);
	ccv_nnc_tensor_t* const tensor_a = ccv_nnc_tensor_new_from_file(GPU_TENSOR_NHWC(000, 32F, 5), "tensor-whole-file-pin.bin", 0, CCV_NNC_TENSOR_MEMORY_MAP_WHOLE_FILE);
	ccv_nnc_tensor_t* const tensor_b = ccv_nnc_tensor_new_from_file(GPU_TENSOR_NHWC(000, 32F, 4), "tensor-whole-file-pin.bin", 4096 * 4 * 4, CCV_NNC_TENSOR_MEMORY_MAP_WHOLE_FILE);
	ccv_nnc_tensor_t* const tensor_c = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 4), 0);
	remove("tensor-whole-file-pin.bin");
	int status_a, status_b, status_c;
	void* const pin_a = mppinmemory(tensor_a->data.u8, &status_a);
	void* const pin_b = mppinmemory(tensor_b->data.u8, &status_b);
	void* const pin_c = mppinmemory(tensor_c->data.u8, &status_c);
	REQUIRE(pin_a != 0, "a whole-file tensor should return a pin reference");
	REQUIRE(pin_a == pin_b, "tensors from one file should share the mapping pin reference");
	REQUIRE(pin_c == 0, "an ordinary Metal buffer should not be pinned");
	REQUIRE_EQ(status_a, 0, "pinning a small mapping should succeed");
	REQUIRE_EQ(status_b, 0, "later pins should report the mapping pin status");
	REQUIRE_EQ(status_c, 0, "skipping an ordinary Metal buffer is not a failure");
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 5), 0);
	ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 4), 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(tensor_a, tensor_b), TENSOR_LIST(a, b), 0);
	const float expected_a[] = {1, 2, 3, 4, 5};
	const float expected_b[] = {4096 * 4 + 1, 4096 * 4 + 2, 4096 * 4 + 3, 4096 * 4 + 4};
	REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, a->data.f32, expected_a, 5, 1e-5, "the first pinned tensor should match its file range");
	REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, b->data.f32, expected_b, 4, 1e-5, "the second pinned tensor should match its file range");
	REQUIRE_EQ(mpunpinmemory(pin_a), 0, "unpinning one owner should succeed");
	ccv_nnc_tensor_free(tensor_a);
	memset(b->data.f32, 0, sizeof(float) * 4);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(tensor_b), TENSOR_LIST(b), 0);
	REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, b->data.f32, expected_b, 4, 1e-5, "the remaining owner should still read its pinned range");
	REQUIRE_EQ(mpunpinmemory(pin_b), 0, "the final unpin should succeed");
	void* const pin_b_again = mppinmemory(tensor_b->data.u8, &status_b);
	REQUIRE(pin_b_again == pin_b, "the mapping should be pinned again after the final unpin");
	REQUIRE_EQ(status_b, 0, "pinning again should succeed");
	memset(b->data.f32, 0, sizeof(float) * 4);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(tensor_b), TENSOR_LIST(b), 0);
	REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, b->data.f32, expected_b, 4, 1e-5, "the pinned again tensor should match its file range");
	REQUIRE_EQ(mpunpinmemory(pin_b_again), 0, "unpinning again should succeed");
	ccv_nnc_tensor_free(tensor_b);
	ccv_nnc_tensor_free(tensor_c);
	ccv_nnc_tensor_free(a);
	ccv_nnc_tensor_free(b);
#endif
}

static int _tensor_xor_encode(const void* const data, const size_t data_size, const int datatype, const int* const dimensions, const int dimension_count, void* const context, void* const encoded, size_t* const encoded_size, ccv_nnc_tensor_param_t* const params, unsigned int* const identifier)
{
	unsigned char* const u8 = (unsigned char*)data;
	unsigned char* const u8enc = (unsigned char*)encoded;
	int i;
	for (i = 0; i < data_size; i++)
		u8enc[i] = u8[i] ^ 0x13;
	*encoded_size = data_size;
	*identifier = 1;
	return 1;
}

static int _tensor_xor_decode(const void* const data, const size_t data_size, const int datatype, const int* const dimensions, const int dimension_count, const unsigned int identifier, void* const context, const ccv_nnc_tensor_param_t tensor_params, ccv_nnc_tensor_t** const tensor_out, void* decoded, size_t* const decoded_size)
{
	if (identifier != 1)
		return 0;
	if (!tensor_out[0])
	{
		tensor_out[0] = ccv_nnc_tensor_new(0, tensor_params, 0);
		if (!decoded)
			decoded = tensor_out[0]->data.u8;
	}
	unsigned char* const u8 = (unsigned char*)data;
	unsigned char* const u8dec = (unsigned char*)decoded;
	const size_t expected_size = *decoded_size;
	int i;
	for (i = 0; i < ccv_min(expected_size, data_size); i++)
		u8dec[i] = u8[i] ^ 0x13;
	*decoded_size = ccv_min(expected_size, data_size);
	return 1;
}

static int _tensor_noop_encode(const void* const data, const size_t data_size, const int datatype, const int* const dimensions, const int dimension_count, void* const context, void* const encoded, size_t* const encoded_size, ccv_nnc_tensor_param_t* const params, unsigned int* const identifier)
{
	return 0;
}

static int _tensor_noop_decode(const void* const data, const size_t data_size, const int datatype, const int* const dimensions, const int dimension_count, const unsigned int identifier, void* const context, const ccv_nnc_tensor_param_t tensor_params, ccv_nnc_tensor_t** const tensor_out, void* const decoded, size_t* const decoded_size)
{
	return 0;
}

TEST_CASE("tensor persistence with encoder / decoder, to / from GPU")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_DATA_TRANSFER_FORWARD, CCV_NNC_BACKEND_MPS) || ccv_nnc_cmd_ok(CCV_NNC_DATA_TRANSFER_FORWARD, CCV_NNC_BACKEND_GPU_REF));
	sqlite3* handle;
	sqlite3_open("tensors_de_g.sqlite3", &handle);
	ccv_nnc_tensor_t* const tensor = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 10, 20, 30), 0);
	int i;
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 1);
	for (i = 0; i < 10 * 20 * 30; i++)
		tensor->data.f32[i] = dsfmt_genrand_open_close(&dsfmt) * 2 - 1;
	ccv_nnc_tensor_t* const tensorG = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 10, 20, 30), 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(tensor), TENSOR_LIST(tensorG), 0);
	ccv_nnc_tensor_io_option_t options = {
		.encode = _tensor_xor_encode,
		.decode = _tensor_xor_decode
	};
	ccv_nnc_tensor_write(tensorG, handle, "y", &options);
	sqlite3_close(handle);
	handle = 0;
	sqlite3_open("tensors_de_g.sqlite3", &handle);
	ccv_nnc_tensor_t* tensor1 = 0;
	ccv_nnc_tensor_read(handle, "y", &options, 0, 0, &tensor1);
	ccv_nnc_tensor_t* tensor2 = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 10), 0);
	ccv_nnc_tensor_read(handle, "y", &options, 0, 0, &tensor2);
	sqlite3_close(handle);
	ccv_nnc_tensor_t* tensor1c = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 10, 20, 30), 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(tensor1), TENSOR_LIST(tensor1c), 0);
	REQUIRE_TENSOR_EQ(tensor1c, tensor, "the first tensor should equal to the second");
	REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, tensor2->data.f32, tensor->data.f32, 10, 1e-5, "the first 10 element should be equal");
	REQUIRE(ccv_nnc_tensor_nd(tensor2->info.dim) == 1, "should be 1-d tensor");
	REQUIRE_EQ(tensor2->info.dim[0], 10, "should be 1-d tensor with 10-element");
	ccv_nnc_tensor_free(tensor1);
	ccv_nnc_tensor_free(tensor1c);
	ccv_nnc_tensor_free(tensor2);
	ccv_nnc_tensor_free(tensor);
	ccv_nnc_tensor_free(tensorG);
}

TEST_CASE("tensor persistence with noop encoder / decoder, to / from GPU")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_DATA_TRANSFER_FORWARD, CCV_NNC_BACKEND_MPS) || ccv_nnc_cmd_ok(CCV_NNC_DATA_TRANSFER_FORWARD, CCV_NNC_BACKEND_GPU_REF));
	sqlite3* handle;
	sqlite3_open("tensors_noop_de_g.sqlite3", &handle);
	ccv_nnc_tensor_t* const tensor = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 10, 20, 30), 0);
	int i;
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 1);
	for (i = 0; i < 10 * 20 * 30; i++)
		tensor->data.f32[i] = dsfmt_genrand_open_close(&dsfmt) * 2 - 1;
	ccv_nnc_tensor_t* const tensorG = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 10, 20, 30), 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(tensor), TENSOR_LIST(tensorG), 0);
	ccv_nnc_tensor_io_option_t options = {
		.encode = _tensor_noop_encode,
		.decode = _tensor_noop_decode
	};
	ccv_nnc_tensor_write(tensorG, handle, "y", &options);
	sqlite3_close(handle);
	handle = 0;
	sqlite3_open("tensors_noop_de_g.sqlite3", &handle);
	ccv_nnc_tensor_t* tensor1 = 0;
	ccv_nnc_tensor_read(handle, "y", &options, 0, 0, &tensor1);
	ccv_nnc_tensor_t* tensor2 = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 10), 0);
	ccv_nnc_tensor_read(handle, "y", &options, 0, 0, &tensor2);
	sqlite3_close(handle);
	ccv_nnc_tensor_t* tensor1c = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 10, 20, 30), 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(tensor1), TENSOR_LIST(tensor1c), 0);
	REQUIRE_TENSOR_EQ(tensor1c, tensor, "the first tensor should equal to the second");
	REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, tensor2->data.f32, tensor->data.f32, 10, 1e-5, "the first 10 element should be equal");
	REQUIRE(ccv_nnc_tensor_nd(tensor2->info.dim) == 1, "should be 1-d tensor");
	REQUIRE_EQ(tensor2->info.dim[0], 10, "should be 1-d tensor with 10-element");
	ccv_nnc_tensor_free(tensor1);
	ccv_nnc_tensor_free(tensor1c);
	ccv_nnc_tensor_free(tensor2);
	ccv_nnc_tensor_free(tensor);
	ccv_nnc_tensor_free(tensorG);
}

TEST_CASE("tensor persistence with type coercion, to / from GPU")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_DATA_TRANSFER_FORWARD, CCV_NNC_BACKEND_MPS) || ccv_nnc_cmd_ok(CCV_NNC_DATA_TRANSFER_FORWARD, CCV_NNC_BACKEND_GPU_REF));
	sqlite3* handle;
	sqlite3_open("tensors_tc_g.sqlite3", &handle);
	ccv_nnc_tensor_t* const tensorf32 = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 10, 20, 30), 0);
	int i;
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 1);
	for (i = 0; i < 10 * 20 * 30; i++)
		tensorf32->data.f32[i] = dsfmt_genrand_open_close(&dsfmt) * 2 - 1;
	ccv_nnc_tensor_t* const tensorf16 = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, 10, 20, 30), 0);
	ccv_nnc_tensor_t* const tensorf16G = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, 10, 20, 30), 0);
	ccv_float_to_half_precision(tensorf32->data.f32, (uint16_t*)tensorf16->data.f16, 10 * 20 * 30);
	for (i = 0; i < 10 * 20 * 30; i++)
		tensorf32->data.f32[i] = dsfmt_genrand_open_close(&dsfmt) * 2 - 1;
	ccv_nnc_tensor_t* const tensorf32G = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 10, 20, 30), 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(tensorf16, tensorf32), TENSOR_LIST(tensorf16G, tensorf32G), 0);
	ccv_nnc_tensor_write(tensorf16G, handle, "x", 0);
	ccv_nnc_tensor_write(tensorf32G, handle, "y", 0);
	sqlite3_close(handle);
	handle = 0;
	sqlite3_open("tensors_tc_g.sqlite3", &handle);
	ccv_nnc_tensor_t* tensor1 = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 10), 0);
	ccv_nnc_tensor_t* tensor1c = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 10), 0);
	ccv_nnc_tensor_read(handle, "x", 0, 0, 0, &tensor1);
	ccv_nnc_tensor_t* tensor2 = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, 10), 0);
	ccv_nnc_tensor_t* tensor2c = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, 10), 0);
	ccv_nnc_tensor_read(handle, "y", 0, 0, 0, &tensor2);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(tensor1, tensor2), TENSOR_LIST(tensor1c, tensor2c), 0);
	sqlite3_close(handle);
	float* tensor1_ref = (float*)ccmalloc(sizeof(float) * 10);
	ccv_half_precision_to_float((uint16_t*)tensorf16->data.f16, tensor1_ref, 10);
	float* tensor2_ret = (float*)ccmalloc(sizeof(float) * 10);
	ccv_half_precision_to_float((uint16_t*)tensor2c->data.f16, tensor2_ret, 10);
	REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, tensor1c->data.f32, tensor1_ref, 10, 1e-3, "the first 10 element should be equal");
	REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, tensor2_ret, tensorf32->data.f32, 10, 1e-3, "the first 10 element should be equal");
	REQUIRE(ccv_nnc_tensor_nd(tensor1->info.dim) == 1, "should be 1-d tensor");
	REQUIRE(ccv_nnc_tensor_nd(tensor2->info.dim) == 1, "should be 1-d tensor");
	REQUIRE_EQ(tensor1->info.dim[0], 10, "should be 1-d tensor with 10-element");
	REQUIRE_EQ(tensor2->info.dim[0], 10, "should be 1-d tensor with 10-element");
	ccv_nnc_tensor_free(tensor1);
	ccv_nnc_tensor_free(tensor2);
	ccv_nnc_tensor_free(tensor1c);
	ccv_nnc_tensor_free(tensor2c);
	ccv_nnc_tensor_free(tensorf16);
	ccv_nnc_tensor_free(tensorf32);
	ccv_nnc_tensor_free(tensorf16G);
	ccv_nnc_tensor_free(tensorf32G);
	ccfree(tensor1_ref);
	ccfree(tensor2_ret);
}

TEST_CASE("tensor persistence with type coercion and encoder / decoder, to / from GPU")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_DATA_TRANSFER_FORWARD, CCV_NNC_BACKEND_MPS) || ccv_nnc_cmd_ok(CCV_NNC_DATA_TRANSFER_FORWARD, CCV_NNC_BACKEND_GPU_REF));
	sqlite3* handle;
	sqlite3_open("tensors_tc_de_g.sqlite3", &handle);
	ccv_nnc_tensor_t* const tensorf32 = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 10, 20, 30), 0);
	int i;
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 1);
	for (i = 0; i < 10 * 20 * 30; i++)
		tensorf32->data.f32[i] = dsfmt_genrand_open_close(&dsfmt) * 2 - 1;
	ccv_nnc_tensor_t* const tensorf16 = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, 10, 20, 30), 0);
	ccv_float_to_half_precision(tensorf32->data.f32, (uint16_t*)tensorf16->data.f16, 10 * 20 * 30);
	for (i = 0; i < 10 * 20 * 30; i++)
		tensorf32->data.f32[i] = dsfmt_genrand_open_close(&dsfmt) * 2 - 1;
	ccv_nnc_tensor_t* const tensorf32G = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 10, 20, 30), 0);
	ccv_nnc_tensor_t* const tensorf16G = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, 10, 20, 30), 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(tensorf16, tensorf32), TENSOR_LIST(tensorf16G, tensorf32G), 0);
	ccv_nnc_tensor_io_option_t options = {
		.encode = _tensor_xor_encode,
		.decode = _tensor_xor_decode
	};
	ccv_nnc_tensor_write(tensorf16G, handle, "x", &options);
	ccv_nnc_tensor_write(tensorf32G, handle, "y", &options);
	sqlite3_close(handle);
	handle = 0;
	sqlite3_open("tensors_tc_de_g.sqlite3", &handle);
	ccv_nnc_tensor_t* tensor1 = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 10), 0);
	ccv_nnc_tensor_t* tensor1c = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 10), 0);
	ccv_nnc_tensor_read(handle, "x", &options, 0, 0, &tensor1);
	ccv_nnc_tensor_t* tensor2 = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, 10), 0);
	ccv_nnc_tensor_t* tensor2c = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, 10), 0);
	ccv_nnc_tensor_read(handle, "y", &options, 0, 0, &tensor2);
	sqlite3_close(handle);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(tensor1, tensor2), TENSOR_LIST(tensor1c, tensor2c), 0);
	float* tensor1_ref = (float*)ccmalloc(sizeof(float) * 10);
	ccv_half_precision_to_float((uint16_t*)tensorf16->data.f16, tensor1_ref, 10);
	float* tensor2_ret = (float*)ccmalloc(sizeof(float) * 10);
	ccv_half_precision_to_float((uint16_t*)tensor2c->data.f16, tensor2_ret, 10);
	REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, tensor1c->data.f32, tensor1_ref, 10, 1e-3, "the first 10 element should be equal");
	REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, tensor2_ret, tensorf32->data.f32, 10, 1e-3, "the first 10 element should be equal");
	REQUIRE(ccv_nnc_tensor_nd(tensor1->info.dim) == 1, "should be 1-d tensor");
	REQUIRE(ccv_nnc_tensor_nd(tensor2->info.dim) == 1, "should be 1-d tensor");
	REQUIRE_EQ(tensor1->info.dim[0], 10, "should be 1-d tensor with 10-element");
	REQUIRE_EQ(tensor2->info.dim[0], 10, "should be 1-d tensor with 10-element");
	ccv_nnc_tensor_free(tensor1);
	ccv_nnc_tensor_free(tensor2);
	ccv_nnc_tensor_free(tensor1c);
	ccv_nnc_tensor_free(tensor2c);
	ccv_nnc_tensor_free(tensorf16);
	ccv_nnc_tensor_free(tensorf32);
	ccv_nnc_tensor_free(tensorf16G);
	ccv_nnc_tensor_free(tensorf32G);
	ccfree(tensor1_ref);
	ccfree(tensor2_ret);
}

TEST_CASE("tensor persistence with type coercion and noop encoder / decoder, to / from GPU")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_DATA_TRANSFER_FORWARD, CCV_NNC_BACKEND_MPS) || ccv_nnc_cmd_ok(CCV_NNC_DATA_TRANSFER_FORWARD, CCV_NNC_BACKEND_GPU_REF));
	sqlite3* handle;
	sqlite3_open("tensors_tc_noop_de_g.sqlite3", &handle);
	ccv_nnc_tensor_t* const tensorf32 = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 10, 20, 30), 0);
	int i;
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 1);
	for (i = 0; i < 10 * 20 * 30; i++)
		tensorf32->data.f32[i] = dsfmt_genrand_open_close(&dsfmt) * 2 - 1;
	ccv_nnc_tensor_t* const tensorf16 = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, 10, 20, 30), 0);
	ccv_float_to_half_precision(tensorf32->data.f32, (uint16_t*)tensorf16->data.f16, 10 * 20 * 30);
	for (i = 0; i < 10 * 20 * 30; i++)
		tensorf32->data.f32[i] = dsfmt_genrand_open_close(&dsfmt) * 2 - 1;
	ccv_nnc_tensor_t* const tensorf32G = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 10, 20, 30), 0);
	ccv_nnc_tensor_t* const tensorf16G = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, 10, 20, 30), 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(tensorf16, tensorf32), TENSOR_LIST(tensorf16G, tensorf32G), 0);
	ccv_nnc_tensor_io_option_t options = {
		.encode = _tensor_noop_encode,
		.decode = _tensor_noop_decode
	};
	ccv_nnc_tensor_write(tensorf16G, handle, "x", &options);
	ccv_nnc_tensor_write(tensorf32G, handle, "y", &options);
	sqlite3_close(handle);
	handle = 0;
	sqlite3_open("tensors_tc_noop_de_g.sqlite3", &handle);
	ccv_nnc_tensor_t* tensor1 = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 10), 0);
	ccv_nnc_tensor_t* tensor1c = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 10), 0);
	ccv_nnc_tensor_read(handle, "x", &options, 0, 0, &tensor1);
	ccv_nnc_tensor_t* tensor2 = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, 10), 0);
	ccv_nnc_tensor_t* tensor2c = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, 10), 0);
	ccv_nnc_tensor_read(handle, "y", &options, 0, 0, &tensor2);
	sqlite3_close(handle);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(tensor1, tensor2), TENSOR_LIST(tensor1c, tensor2c), 0);
	float* tensor1_ref = (float*)ccmalloc(sizeof(float) * 10);
	ccv_half_precision_to_float((uint16_t*)tensorf16->data.f16, tensor1_ref, 10);
	float* tensor2_ret = (float*)ccmalloc(sizeof(float) * 10);
	ccv_half_precision_to_float((uint16_t*)tensor2c->data.f16, tensor2_ret, 10);
	REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, tensor1c->data.f32, tensor1_ref, 10, 1e-3, "the first 10 element should be equal");
	REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, tensor2_ret, tensorf32->data.f32, 10, 1e-3, "the first 10 element should be equal");
	REQUIRE(ccv_nnc_tensor_nd(tensor1->info.dim) == 1, "should be 1-d tensor");
	REQUIRE(ccv_nnc_tensor_nd(tensor2->info.dim) == 1, "should be 1-d tensor");
	REQUIRE_EQ(tensor1->info.dim[0], 10, "should be 1-d tensor with 10-element");
	REQUIRE_EQ(tensor2->info.dim[0], 10, "should be 1-d tensor with 10-element");
	ccv_nnc_tensor_free(tensor1);
	ccv_nnc_tensor_free(tensor2);
	ccv_nnc_tensor_free(tensor1c);
	ccv_nnc_tensor_free(tensor2c);
	ccv_nnc_tensor_free(tensorf16);
	ccv_nnc_tensor_free(tensorf32);
	ccv_nnc_tensor_free(tensorf16G);
	ccv_nnc_tensor_free(tensorf32G);
	ccfree(tensor1_ref);
	ccfree(tensor2_ret);
}

#include "case_main.h"
