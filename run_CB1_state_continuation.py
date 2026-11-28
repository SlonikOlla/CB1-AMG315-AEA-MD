#!/usr/bin/env python3

import argparse
import os
import sys

from openmm import *
from openmm.app import *
from openmm.unit import *


parser = argparse.ArgumentParser()
parser.add_argument("--pdb", required=True)
parser.add_argument("--system", required=True)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--prefix", required=True)
parser.add_argument("--steps", type=int, default=5000000)
parser.add_argument("--expected-start-step", type=int, required=True)

args = parser.parse_args()


for path in (args.pdb, args.system, args.checkpoint):
    if not os.path.isfile(path):
        raise FileNotFoundError(path)

outdir = os.path.dirname(args.prefix)
os.makedirs(outdir, exist_ok=True)

# Never overwrite production outputs.
extensions = [
    ".dcd",
    ".chk",
    ".log",
    "_state.xml",
    "_final.pdb",
]

for ext in extensions:
    target = args.prefix + ext
    if os.path.exists(target):
        raise RuntimeError(
            f"REFUSING TO OVERWRITE EXISTING OUTPUT: {target}"
        )


print("PDB:", args.pdb)
print("SYSTEM:", args.system)
print("CHECKPOINT:", args.checkpoint)
print("PREFIX:", args.prefix)
print("STEPS:", args.steps)

pdb = PDBFile(args.pdb)

with open(args.system) as f:
    system = XmlSerializer.deserialize(f.read())

# Match established THC/CP55940 production conditions.
system.addForce(
    MonteCarloMembraneBarostat(
        1*bar,
        0*bar*nanometer,
        310*kelvin,
        MonteCarloMembraneBarostat.XYIsotropic,
        MonteCarloMembraneBarostat.ZFree,
        25
    )
)

integrator = LangevinMiddleIntegrator(
    310*kelvin,
    1/picosecond,
    0.002*picoseconds
)

platform = Platform.getPlatformByName("OpenCL")

simulation = Simulation(
    pdb.topology,
    system,
    integrator,
    platform,
    {"Precision": "mixed"}
)

print("Loading checkpoint:", args.checkpoint)
simulation.loadState(args.checkpoint)
simulation.currentStep = args.expected_start_step
print("Portable XML state loaded")
print("Restored step:", simulation.currentStep)
print("Restored time:", simulation.context.getTime())


print("Platform:", simulation.context.getPlatform().getName())
print("Starting step:", simulation.currentStep)

EXPECTED_START_STEP = args.expected_start_step
EXPECTED_FINAL_STEP = EXPECTED_START_STEP + args.steps

if args.steps <= 0 or EXPECTED_START_STEP < 0:
    raise ValueError("Steps must be positive and start step nonnegative")

if simulation.currentStep != EXPECTED_START_STEP:
    raise RuntimeError(
        f"Expected checkpoint at step {EXPECTED_START_STEP}, "
        f"found {simulation.currentStep}"
    )

print("Starting time:", simulation.context.getState().getTime())

simulation.reporters.append(
    DCDReporter(args.prefix + ".dcd", 5000)
)

simulation.reporters.append(
    StateDataReporter(
        args.prefix + ".log",
        5000,
        step=True,
        time=True,
        potentialEnergy=True,
        kineticEnergy=True,
        totalEnergy=True,
        temperature=True,
        volume=True,
        density=True,
        speed=True,
        remainingTime=True,
        totalSteps=args.steps,
        separator="\t"
    )
)

simulation.reporters.append(
    CheckpointReporter(
        args.prefix + ".chk",
        25000
    )
)

print("Running continuation...")
simulation.step(args.steps)

print("Final step:", simulation.currentStep)

if simulation.currentStep != EXPECTED_FINAL_STEP:
    raise RuntimeError(
        f"Expected final step {EXPECTED_FINAL_STEP}, "
        f"found {simulation.currentStep}"
    )

print("Final time:", simulation.context.getState().getTime())

final_state = simulation.context.getState(
    getPositions=True,
    getVelocities=True,
    getParameters=True,
    enforcePeriodicBox=True
)

with open(args.prefix + "_state.xml", "w") as f:
    f.write(XmlSerializer.serialize(final_state))

simulation.topology.setPeriodicBoxVectors(
    final_state.getPeriodicBoxVectors()
)

with open(args.prefix + "_final.pdb", "w") as f:
    PDBFile.writeFile(
        simulation.topology,
        final_state.getPositions(),
        f,
        keepIds=True
    )

print("CONTINUATION COMPLETE")
