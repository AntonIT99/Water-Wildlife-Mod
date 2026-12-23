package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.entity.WildFish;

import net.minecraft.util.Mth;
import net.minecraft.world.entity.ai.control.MoveControl;

/**
 * Swims like a fish: always forwards, turning and tilting towards the goal instead of sliding to it.
 * Unlike vanilla's, it also works without a path, which is what makes following a shoal cheap.
 */
public class FishMoveControl extends MoveControl
{
    private static final float MAX_TURN = 14.0F;
    private static final float MAX_TILT_CHANGE = 5.0F;
    private static final float STEEPEST_TILT = 50.0F;

    private final WildFish fish;

    public FishMoveControl(WildFish fish)
    {
        super(fish);
        this.fish = fish;
    }

    /** So close to its goal a fish stops. */
    static double arrivalDistance(WildFish fish)
    {
        return 0.4 * fish.lengthInBlocks();
    }

    /** Lets the fish glide to a halt. */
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
        double arrived = arrivalDistance(this.fish);
        if (this.operation != Operation.MOVE_TO || x * x + y * y + z * z < arrived * arrived || !this.fish.isInWater())
        {
            this.operation = Operation.WAIT;
            this.fish.setSpeed(0.0F);
            this.fish.setZza(0.0F);
            this.fish.setYya(0.0F);
            this.fish.setXRot(Mth.approachDegrees(this.fish.getXRot(), 0.0F, MAX_TILT_CHANGE));
            return;
        }

        double level = Math.sqrt(x * x + z * z);
        double distance = Math.sqrt(level * level + y * y);
        double facing = 1.0;
        // With the goal straight above or below there is no direction to face, and turning would never end.
        if (level > 0.5 * this.fish.lengthInBlocks())
        {
            float direction = (float) (Mth.atan2(z, x) * Mth.RAD_TO_DEG) - 90.0F;
            // Slower while facing the wrong way, so it turns on the spot instead of circling its goal.
            facing = Mth.clamp(1.2 - Math.abs(Mth.degreesDifference(this.fish.getYRot(), direction)) / 90.0, 0.0, 1.0);
            this.fish.setYRot(rotlerp(this.fish.getYRot(), direction, MAX_TURN));
            this.fish.yBodyRot = this.fish.getYRot();
            this.fish.yHeadRot = this.fish.getYRot();
        }

        float tilt = Mth.clamp((float) (-Mth.atan2(y, level) * Mth.RAD_TO_DEG), -STEEPEST_TILT, STEEPEST_TILT);
        this.fish.setXRot(Mth.approachDegrees(this.fish.getXRot(), tilt, MAX_TILT_CHANGE));

        // A fish rises and sinks more steeply than it tilts, so the way goes to the goal, not to its nose.
        this.fish.setSpeed(this.fish.thrust(this.speedModifier));
        this.fish.setZza((float) (level / distance * facing));
        this.fish.setYya((float) (y / distance));
    }
}
