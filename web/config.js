'use strict';
// The ONE place where display names live. "GPU Dojo" and "LeetCUDA" are working titles; the owner will rename
// them later (and add more languages). Route names (#/arena, #/puzzles) and API paths are deliberately neutral
// and do not read from here. Every UI string that names the platform, a track, a kind, a difficulty, a verdict,
// a status or a tier comes from this object.
window.APP = {
  platform: 'GPU Dojo',
  learnTrack: 'CUDA Puzzles',     // the guided "Learn" track (#/puzzles)
  learnShort: 'Puzzles',          // its short name in the nav
  practiceTrack: 'LeetCUDA',      // the problem bank (#/arena)

  hero: 'Learn GPU programming, then get fast at it.',
  subline: 'Learn the ideas in guided puzzles, then sharpen them on a bank of real GPU problems.',
  learnBlurb: 'Guided puzzles with a short lesson each. You write one kernel; the launch configuration is chosen for you.',
  practiceBlurb: 'A bank of problems from Easy to Hard. You write solve(), choose the kernels and the launch configuration, and get a verdict.',

  // Learning tracks (one per language). `route` is where its puzzle list lives; the CUDA track keeps #/puzzles.
  tracks: {
    cuda: { name: 'CUDA Puzzles', short: 'Puzzles', language: 'CUDA C++', route: '#/puzzles',
      blurb: 'Write real CUDA C++ kernels, one idea at a time. The best place to start.' },
    triton: { name: 'Triton Puzzles', short: 'Triton', language: 'Triton (Python)', route: '#/learn/triton',
      blurb: 'Write GPU kernels in Python with Triton: you work on blocks of values and the compiler handles the threads.' },
    metal: { name: 'Metal Puzzles', short: 'Metal', language: 'Metal (MSL)', route: '#/learn/metal',
      blurb: 'Write GPU kernels for Apple Silicon in the Metal Shading Language. Runs on a Mac.' },
  },
  startHere: 'Start here',
  comingSoon: 'Coming soon',
  comingSoonText: 'This track has no puzzles yet. Its lessons will appear here.',

  // The "what can this machine run" panel and the disabled-Run messages.
  system: {
    title: 'What this machine can run',
    intro: 'Checked by running the real tools on this machine. Lessons and editing work everywhere; Run and Submit need the language to work here.',
    canRun: 'On this machine you can run:',
    cannotRun: 'You can’t run:',
    because: 'because',
    fix: 'Fix:',
    checking: 'Checking…',
    refresh: 'Check again',
    refreshing: 'Checking…',
    unavailable: 'Could not check this machine',
    runDisabled: 'Run and Submit are disabled: ',
    runnableFilter: 'Runnable here',
    runnableFilterTip: 'Show only problems with a language that can run on this machine',
    runningOn: 'Ran on',
    noGpuInfo: 'No GPU information is available on this machine.',
  },

  difficulties: { Easy: 'Easy', Medium: 'Medium', Hard: 'Hard' },
  statuses: { todo: 'Todo', attempted: 'Attempted', solved: 'Solved' },
  tiers: { gold: 'Gold', silver: 'Silver', bronze: 'Bronze', slow: 'Slow', 'very slow': 'Very slow' },

  // Problem kinds (plan section 11): badge text, one-line description (tooltip + filter help).
  kinds: {
    kernel: { name: 'Kernel', short: 'Write solve() on device pointers. Teaches kernel-level parallelism and optimization.' },
    program: { name: 'Program', short: 'Write solve() on host pointers: you own cudaMalloc, copies, streams and cleanup. Timed end to end.' },
    design: { name: 'Design', short: 'Implement a stateful create/operate/destroy API, driven by a sequence of operations (like LeetCode Design).' },
  },

  // Verdict display names, keyed by the API's verdict strings (unknown verdicts display as-is).
  verdicts: {
    'Accepted': 'Accepted', 'Passed': 'Passed', 'Wrong Answer': 'Wrong Answer', 'Compile Error': 'Compile Error',
    'Runtime Error': 'Runtime Error', 'Time Limit Exceeded': 'Time Limit Exceeded', 'Memory Error': 'Memory Error',
    'Race Detected': 'Race Detected', 'Resource Limit Exceeded': 'Resource Limit Exceeded', 'Memory Leak': 'Memory Leak',
  },

  consoleTabs: { testcase: 'Testcase', result: 'Test Result' },
  problemTabs: { description: 'Description', editorial: 'Editorial', solutions: 'Solutions', submissions: 'Submissions' },
  languageFallback: 'CUDA C++',
  languageFilter: 'Language',
  languageStatus: { full: '', adapted: 'adapted for Triton', none: 'CUDA only' },
  languageComingSoon: 'coming soon',
  languageUnavailable: 'CUDA only',
  gpuLabel: 'Your GPU',
};

/** Document title helper: title('Reduction Sum', APP.practiceTrack) -> "Reduction Sum · LeetCUDA". */
function pageTitle(...parts) {
  return parts.filter(Boolean).join(' · ') || window.APP.platform;
}
