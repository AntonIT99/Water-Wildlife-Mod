package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.biology.SwimStyle;
import com.wolffsmod.waterwildlife.entity.WildJellyfish;

import net.minecraft.util.Mth;
import net.minecraft.world.entity.ai.control.MoveControl;

/** Moves a jellyfish, which has no front: it leans the top of its bell to where it goes, and hangs upright while it rises, sinks or rests. */
public class DriftControl extends MoveControl
{
    /** So close to its goal it stops, as a share of the width of its bell. */
    private static final double ARRIVAL = 0.4;
    private static final float MAX_TURN = 4.0F;
    private static final float MAX_LEAN_CHANGE = 1.5F;
    /** Leaning, in degrees, while it swims on the level: between these two, and changing over half a minute or so. */
    private static final float SLIGHTEST_LEAN = 15.0F;
    private static final float DEEPEST_LEAN = 60.0F;
    private static final double LEAN_CHANGES = 0.01;

    private final WildJellyfish fish;

    public DriftControl(WildJellyfish fish)
    {
        super(fish);
        this.fish = fish;
    }

    public void stop()
    {
        this.operation = Operation.WAIT;
    }

    @Override
    public void tick()
    {
        double x = this.wantedX - this.fish.getX();
        double y = this.wantedY - this.fish.getY();
        double z = this.wantedZ - this.fish.getZ();
        double arrived = ARRIVAL * this.fish.lengthInBlocks();
        if (this.operation != Operation.MOVE_TO || x * x + y * y + z * z < arrived * arrived || !this.fish.isInWater())
        {
            this.operation = Operation.WAIT;
            this.fish.setSpeed(0.0F);
            this.fish.setZza(0.0F);
            this.fish.setYya(0.0F);
            lean(0.0F);
            return;
        }
        double level = Math.sqrt(x * x + z * z);
        double distance = Math.sqrt(level * level + y * y);
        double facing = 1.0;
        if (level > 0.2 * this.fish.lengthInBlocks())
        {
            float direction = (float) (Mth.atan2(z, x) * Mth.RAD_TO_DEG) - 90.0F;
            facing = Mth.clamp(1.2 - Math.abs(Mth.degreesDifference(this.fish.getYRot(), direction)) / 90.0, 0.0, 1.0);
            this.fish.setYRot(rotlerp(this.fish.getYRot(), direction, MAX_TURN));
            this.fish.yBodyRot = this.fish.getYRot();
            this.fish.yHeadRot = this.fish.getYRot();
        }
        // What lies on the surface stands upright there.
        lean(this.fish.biology().swimStyle() == SwimStyle.FLOATING ? 0.0F : (float) (usualLean() * level / distance));
        this.fish.setSpeed(this.fish.thrust(this.speedModifier));
        this.fish.setZza((float) (level / distance * facing));
        this.fish.setYya((float) (y / distance));
    }

    /** Of its own for every animal, so that a swarm does not lean like one. */
    private double usualLean()
    {
        return Mth.lerp(0.5 + 0.5 * Math.sin(this.fish.tickCount * LEAN_CHANGES + this.fish.getId() * 2.4), SLIGHTEST_LEAN, DEEPEST_LEAN);
    }

    private void lean(float wanted)
    {
        this.fish.setXRot(Mth.approachDegrees(this.fish.getXRot(), wanted, MAX_LEAN_CHANGE));
    }
}
