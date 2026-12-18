package main

/*
#cgo windows CFLAGS: -I"C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.8/include"
#cgo windows LDFLAGS: -L. -lrules -L"C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.8/lib/x64" -lcudart -lcuda
#cgo !windows LDFLAGS: -L. -lrules -lcudart -lcuda
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <cuda.h>
#include <cuda_runtime.h>

void allocateDictionary(char **d_wordlist, uint8_t **d_wordlistLengths, int wordlistCount, cudaStream_t stream);
void pushDictionary(char *h_wordlist, uint8_t *h_wordlistLengths, char **d_wordlist, uint8_t **d_wordlistLengths, int wordlistCount, cudaStream_t stream);
void overwriteDictionary(char **d_wordlist, uint8_t **d_wordlistLengths, char **d_overwrite, uint8_t **d_overwriteLengths, int wordlistCount, cudaStream_t stream);
void resetDictionary(char **d_wordlist, uint8_t **d_wordlistLengths, int wordlistCount, cudaStream_t stream);
void pullDictionary(char **d_wordlist, uint8_t **d_wordlistLengths, char *h_wordlist, uint8_t *h_wordlistLengths, int wordlistCount, cudaStream_t stream);
void deallocateDictionary(char *d_wordlist, uint8_t *d_wordlistLengths, cudaStream_t stream);

void allocateHashes(uint64_t **d_hashes, int hashCount, cudaStream_t stream);
void pushHashes(uint64_t *h_hashes, uint64_t **d_hashes, int hashCount, cudaStream_t stream);
void overwriteHashes(uint64_t **d_hashes, uint64_t **d_overwrite, int hashCount, cudaStream_t stream);
void pullHashes(uint64_t **d_hashes, uint64_t *h_hashes, int hashCount, cudaStream_t stream);
void deallocateHashes(uint64_t *d_hashes, cudaStream_t stream);

void initializeHitCount(uint64_t **d_hitCount, cudaStream_t stream);
void pullHitCount(uint64_t *d_hitCount, uint64_t* h_hitCount, cudaStream_t stream);
void resetHitCount(uint64_t **d_hitCount, cudaStream_t stream);
void deallocateHitCount(uint64_t *d_hitCount, cudaStream_t stream);

void computeXXHashes(char* d_words, int* d_lengths, uint64_t seed, uint64_t* d_hashes, int numWords);
void computeXXHashesWithHits(char *processedDict, uint8_t *processedLengths, uint64_t seed, const uint64_t *originalHashes, int originalCount, uint64_t *compareHashes, int compareCount, uint64_t *hitCount, uint64_t *matchingHashes, cudaStream_t stream);
uint64_t computeXXHashesWithCount(char *processedDict, uint8_t *processedLengths, const uint64_t *originalHashes, int originalCount, uint64_t *compareHashes, int compareCount, uint64_t *hitCount, uint64_t *matchingHashes, uint64_t seed, cudaStream_t stream);
void computeCountFast(char *d_processedDict, uint8_t *d_processedLengths, char *d_target, uint8_t *d_targetLengths, char *d_matching, uint8_t *d_matchingLengths, int wordlistCount, int targetCount, uint64_t *hitCount, cudaStream_t stream, bool storeHits);
*/
import "C"
import (
	"log"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/schollz/progressbar/v3"
)

func generatePhase2(cli CLI) {
	var startup sync.WaitGroup
	startup.Add(1)
	var targetHashes []uint64
	var targetCount int
	if fileExists(stateHashFile) {
		go func() {
			var err error
			defer startup.Done()
			targetHashes, err = loadCompareDictState(stateHashFile)
			if err != nil {
				log.Printf("Error loading hash state: %v", err)
				return
			}
			targetCount = len(targetHashes)
			log.Printf("Loaded %d target hashes from state file.\n", targetCount)
		}()
	} else {
		go func() {
			defer startup.Done()
			targetHashes = loadHashedWordlist(cli.Optimize.Target)
			targetCount = len(targetHashes)
		}()
	}
	wordlist, wordlistLengths, wordlistCount, _ := loadWordlist(cli.Optimize.Wordlist)
	startup.Wait()

	log.Println("Loading Rule Scores")
	deviceCount := CUDAGetDeviceCount()
	log.Printf("Detected %d GPU devices. Sorting rules (can take a minute+)", deviceCount)
	var rules []ruleObj
	if fileExists(stateFile) {
		log.Println("Loading from state file...")
		rules = loadStateScores(stateFile)
	} else {
		// Load from original file
		rules = loadRuleScores(cli.Optimize.ScoreFile)

		// Sort rules by fitness
		sort.Slice(rules, func(i, j int) bool {
			return rules[i].Fitness > rules[j].Fitness
		})
		for id := range rules {
			rules[id].ID = uint64(id + 1)
		}
	}
	log.Printf("Loaded %d Rule Scores", len(rules))

	// Start processing
	// Start processing
	// Start processing. Don't assume they are sorted properly but ensure they are.

	// Convert to 2d byte array in chunks of size MaxLen
	wordlistBytes := make([]byte, (wordlistCount)*MaxLen)
	for i, word := range wordlist {
		copy(wordlistBytes[i*MaxLen:], word)
	}
	wordlist = nil

	// Set last fitness to rule 1 or the last processed rule from state.
	lastBestFitness := rules[0].Fitness
	if fileExists(stateFile) {
		var lastLine string
		previousResults, _, _, _ := loadWordlist(cli.Optimize.OutputFile)
		for _, result := range previousResults {
			lastLine = result
		}
		log.Printf("Last Line: %s\n", lastLine)
		if lastLine != "" {
			parts := strings.Split(lastLine, "\t")
			if len(parts) > 0 {
				fitness, err := strconv.Atoi(parts[0])
				if err == nil {
					lastBestFitness = uint64(fitness)
				}
			}
		}
	}

	var bestRule *ruleObj
	var hashedWords []uint64

	processed := 0
	processBar := progressbar.NewOptions(len(rules),
		progressbar.OptionSetPredictTime(true),
		progressbar.OptionShowDescriptionAtLineEnd(),
		progressbar.OptionSetRenderBlankState(true),
		progressbar.OptionThrottle(1000*time.Millisecond),
		progressbar.OptionShowElapsedTimeOnFinish(),
		progressbar.OptionSetWidth(25),
		progressbar.OptionShowIts(),
		progressbar.OptionShowCount(),
	)

	chosenRuleIDs := make(map[uint64]struct{}, len(rules)) // todo: move this to state?
	// todo: get multiple chunks of rules per layer with all their founds.
	for lastBestFitness > 0 {
		rules, bestRule, hashedWords = processRuleRound(
			rules,
			deviceCount,
			&wordlistBytes,
			&wordlistLengths,
			&targetHashes,
			wordlistCount,
			targetCount,
			lastBestFitness,
		)
		if bestRule.LastFitness == 0 { // no rule adds anything: done
			break
		}
		lastBestFitness = bestRule.LastFitness
		rules[bestRule.ID-1].LastFitness = 0 // ID starts at 1
		chosenRuleIDs[bestRule.ID] = struct{}{}

		hitCount := 0
		targetHashes, hitCount = cleanWords(targetHashes, hashedWords)
		targetCount = len(targetHashes)

		//log.Printf("Line [%d] Found %d new", bestRule.ID, lastBestFitness)
		appendScoreToFile(cli.Optimize.OutputFile, uint64(hitCount), bestRule)
		processBar.Add(1)

		processed += 1
		if processed%cli.Optimize.SaveEvery == 0 {
			// Sort rules by LastFitness in descending order
			err := saveState(stateFile, stateHashFile, &rules, targetHashes)
			if err != nil {
				log.Printf("Error saving state: %v", err)
				return // state file is corrupt, better to stop early.
			}
		}
	}
	// Append remaining rules with 0 score.
	//	for _, rule := range rules {
	//		if _, exists := chosenRuleIDs[rule.ID]; exists {
	//			continue
	//		}
	//		appendScoreToFile(cli.Optimize.OutputFile, 0, &rule)
	//	}

	err := saveState(stateFile, stateHashFile, &rules, targetHashes)
	if err != nil {
		log.Printf("Error saving state: %v", err)
		return // state file is corrupt, better to stop early.
	}
	processBar.Finish()
	processBar.Close()
}

func processRuleRound(rules []ruleObj, deviceCount int, wordlistBytes *[]byte, wordlistLengths *[]uint8, targetHashes *[]uint64, wordlistCount int, targetCount int, lastFitness uint64) ([]ruleObj, *ruleObj, []uint64) {
	deviceCount = CUDAGetDeviceCount()
	ruleChan := make(chan *ruleObj, deviceCount)
	var writerMutex sync.Mutex
	var wg sync.WaitGroup
	wg.Add(deviceCount)

	// Start from an empty rule with no hits. Starting from &rules[0] made the send loop below skip
	// every rule in the first round (rules[0].LastFitness equals its Fitness), so the top rule was
	// "chosen" without being run and its founds were never removed from the target.
	currentBestFitnessRule := &ruleObj{}
	hashedWords := make([]uint64, 0)

	for i := 0; i < deviceCount; i++ {
		go func() {
			runtime.LockOSThread()
			CUDASetDevice(i)
			stream := CUDAInitializeStream()
			gpuWordlist, gpuWordlistLengths := cudaInitializeDict(wordlistBytes, wordlistLengths, wordlistCount, stream)

			processedHashes := make([]uint64, wordlistCount)
			gpuProcessed, gpuProcessedLengths := cudaInitializeDict(wordlistBytes, wordlistLengths, wordlistCount, stream)
			gpuProcessedHashes := cudaInitializeHashes(&processedHashes, wordlistCount, stream)

			gpuFoundHashes := cudaInitializeHashes(&processedHashes, wordlistCount, stream)
			gpuTargetHashes := cudaInitializeHashes(targetHashes, targetCount, stream)
			gpuHitCount := cudaInitializeHitCount(stream)

			// Clean up after we finish working
			defer func(
				gpuWordlist *C.char, gpuWordlistLengths *C.uint8_t,
				gpuProcessed *C.char, gpuProcessedLengths *C.uint8_t,
				gpuProcessedHashes *C.uint64_t,
				gpuFoundHashes *C.uint64_t,
				gpuTargetHashes *C.uint64_t,
				gpuHitCount *C.uint64_t,
				stream C.cudaStream_t,
			) {
				cudaDeinitializeDict(gpuWordlist, gpuWordlistLengths, stream)
				cudaDeinitializeDict(gpuProcessed, gpuProcessedLengths, stream)
				cudaDeinitializeHashes(gpuProcessedHashes, stream)
				cudaDeinitializeHashes(gpuFoundHashes, stream)
				cudaDeinitializeHashes(gpuTargetHashes, stream)
				cudaDeinitializeHitCount(gpuHitCount, stream)
				CUDADeinitializeStream(stream)
				runtime.UnlockOSThread()
				wg.Done()
			}(
				gpuWordlist, gpuWordlistLengths,
				gpuProcessed, gpuProcessedLengths,
				gpuProcessedHashes,
				gpuFoundHashes,
				gpuTargetHashes,
				gpuHitCount,
				stream,
			)

			// Initialize processed variables for this worker
			// Process each rule received from the channel and binary search the results against the original wordlist
			// to extract new entries that don't already exist. originalHashes lives per gpu device
			for rule := range ruleChan {
				hits := CUDASingleRuleScore(
					&rule.RuleLine,
					gpuWordlist, gpuWordlistLengths,
					gpuProcessed, gpuProcessedLengths,
					gpuProcessedHashes, wordlistCount,
					gpuTargetHashes, targetCount,
					gpuHitCount,
					gpuFoundHashes,
					stream,
				)

				// Update results per rule (no mutex needed)
				rule.LastFitness = hits
				if hits >= currentBestFitnessRule.LastFitness {
					// double validation with mutex to guarantee it's accurate
					writerMutex.Lock()
					if hits == currentBestFitnessRule.LastFitness {
						// If it's smaller in operations with the same hits, take that instead
						if len(rule.RuleLine) < len(currentBestFitnessRule.RuleLine) {
							currentBestFitnessRule = rule
							hashedWords = CUDAGetHashes(hits, gpuFoundHashes, stream)
						}
					} else if hits > currentBestFitnessRule.LastFitness {
						currentBestFitnessRule = rule
						hashedWords = CUDAGetHashes(hits, gpuFoundHashes, stream)
					}
					writerMutex.Unlock()
				}
			}
		}()
	}

	// Send all rules to the workers
	for i := range rules {
		if rules[i].LastFitness == 0 { // Must have the potential to be better
			continue
		}
		if lastFitness == 0 {
			ruleChan <- &rules[i]
			continue
		}

		// below are extra conditionals that can be added to boost performance.
		// I tried making something dynamic, but the input & test cases are too diverse
		// to make it work consistently. So I'm leaving it up to the developers.
		//if rules[i].LastFitness >= 10000 && rules[i].LastFitness < 1000000 && rules[i].LastFitness*10 < lastFitness*8 {
		//	continue
		//}
		//
		//if rules[i].LastFitness < 10000 && rules[i].LastFitness+5 < lastFitness {
		//	continue
		//}
		//
		//if rules[i].LastFitness < 5000 && rules[i].LastFitness+2 < lastFitness {
		//	continue
		//}
		//
		//if lastFitness > 502 && rules[i].LastFitness < 500 {
		//	continue
		//}
		//
		//if lastFitness > 102 && rules[i].LastFitness < 100 {
		//	continue
		//}

		if rules[i].LastFitness <= currentBestFitnessRule.LastFitness { // Skip if it is the same. Higher speed
			continue
		}

		if rules[i].Fitness <= currentBestFitnessRule.LastFitness { // No potentials left
			break
		}
		ruleChan <- &rules[i]
	}

	close(ruleChan)
	wg.Wait()
	return rules, currentBestFitnessRule, hashedWords
}
