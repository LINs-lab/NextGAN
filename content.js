window.NEXTGAN_CONTENT = {
  featuredSampleIds: ["11", "14", "15", "04"].map(
    (id) => "h3-fl2va-g5000-demo17-" + id,
  ),
  baselines: {
    AnyFlow: "https://nvlabs.github.io/AnyFlow/",
    rCM: "https://research.nvidia.com/labs/cosmos-lab/rcm/",
    DMAD: "https://yzmblog.github.io/projects/DMAD/",
    PDMD: "https://pdmd2026.github.io/",
  },
  methods: {
    nextgan: {
      image: "assets/method-nextgan-paper-dark.svg",
      alt: "NextGAN paper figure showing how a scalar potential guides a generator update.",
      description:
        "NextGAN fits the gradient of a scalar potential to the displacement along a straight path. With the critic fixed, the generator raises the potential at its generated endpoint.",
    },
    nextgan2: {
      image: "assets/method-nextgan2-paper-dark.svg",
      alt: "NextGAN2.0 paper figure showing scalar and vector fields within the same objective.",
      description:
        "NextGAN2.0 predicts the displacement directly. Moving the generated endpoint changes both the target displacement and the input to the critic. The generator differentiates through both paths.",
    },
  },
};
