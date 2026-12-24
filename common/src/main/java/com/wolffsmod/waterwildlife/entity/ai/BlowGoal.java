package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.entity.WildFish;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.world.entity.ai.goal.Goal;
import net.minecraft.world.phys.Vec3;

import java.util.EnumSet;

/**
 * Comes up to breathe as a whale does: glides to the surface until its blowhole is out of the water, blows several times while it
 * swims on there, and goes down again. Under ice or a roof it tries again later. It never drowns, or a player's building could kill it
 * unseen.
 */
public class BlowGoal extends Goal
{
    /** As a multiple of its cruising speed. */
    private static final double HASTE = 1.5;
    private static final int LONGEST_RISE = 1200;
    private static final int FEWEST_BLOWS = 3;
    private static final int MOST_BLOWS = 5;
    private static final int BETWEEN_BLOWS = 120;
    private static final int DIVE = 100;
    private static final int PAUSE_AFTER_FAILURE = 200;
    /** Out of the water at the blow, in blocks. */
    private static final double EMERGES = 0.15;
    /** Degrees it bears away before a bank. In a river it is never far from one. */
    private static final float VEER = 60.0F;

    private final WildFish fish;
    private int untilTry;
    private int blows;
    private int untilBlow;
    private int ticks;
    private float veer;
    private boolean diving;
    private boolean done;

    public BlowGoal(WildFish fish)
    {
        this.fish = fish;
        setFlags(EnumSet.of(Flag.MOVE));
    }

    @Override
    public boolean canUse()
    {
        if (!this.fish.needsAir() || this.untilTry-- > 0 || !this.fish.isInWater())
            return false;
        if (surface() != null)
            return true;
        this.untilTry = reducedTickDelay(PAUSE_AFTER_FAILURE);
        return false;
    }

    @Override
    public boolean canContinueToUse()
    {
        return !this.done && this.fish.isInWater();
    }

    @Override
    public boolean requiresUpdateEveryTick()
    {
        return true;
    }

    @Override
    public void start()
    {
        this.blows = this.fish.getRandom().nextIntBetweenInclusive(FEWEST_BLOWS, MOST_BLOWS);
        this.untilBlow = 0;
        this.ticks = 0;
        this.veer = this.fish.getRandom().nextBoolean() ? VEER : -VEER;
        this.diving = false;
        this.done = false;
        // It would go on along its last path and steer against this goal.
        this.fish.getNavigation().stop();
    }

    @Override
    public void stop()
    {
        this.fish.halt();
    }

    @Override
    public void tick()
    {
        this.ticks++;
        if (this.diving)
        {
            // Steeply enough to raise the tail, but the roaming that follows decides how deep it goes.
            glide(-0.5 * this.fish.lengthInBlocks(), HASTE);
            this.done = this.ticks > DIVE || !OpenWater.isClearAhead(this.fish, 0.1 * this.fish.lengthInBlocks());
            return;
        }
        Vec3 surface = surface();
        if (surface == null || this.ticks > LONGEST_RISE)
        {
            this.untilTry = reducedTickDelay(PAUSE_AFTER_FAILURE);
            this.done = true;
            return;
        }
        double missing = surface.y + EMERGES - this.fish.blowhole().y;
        if (this.untilBlow > 0)
            this.untilBlow--;
        else if (missing <= EMERGES)
        {
            this.fish.blow();
            this.fish.breathe();
            this.untilBlow = BETWEEN_BLOWS;
            this.blows--;
            this.ticks = 0;
        }
        if (this.blows <= 0 && this.untilBlow <= 0)
        {
            this.diving = true;
            this.ticks = 0;
            return;
        }
        // A little more than is missing, because the last bit of the way would else take for ever.
        glide(missing > EMERGES ? missing + 0.08 * this.fish.lengthInBlocks() : missing, missing > 1.0 ? HASTE : 1.0);
    }

    /**
     * Straight on, and so much up or down for one length of its body. Not along a path, whatever its size: paths lead to whole blocks, and
     * the blowhole of a dolphin would stay half a block below the surface.
     */
    private void glide(double climb, double speed)
    {
        Vec3 ahead = Vec3.directionFromRotation(0.0F, this.fish.getYRot());
        Vec3 snout = this.fish.position().add(ahead.scale(0.5 * this.fish.bodyLength() + 1.0)).add(0.0, 0.5 * this.fish.getBbHeight(), 0.0);
        if (!OpenWater.isWater(this.fish.level(), BlockPos.containing(snout)))
            ahead = Vec3.directionFromRotation(0.0F, this.fish.getYRot() + this.veer);
        ahead = ahead.scale(this.fish.lengthInBlocks());
        this.fish.getMoveControl().setWantedPosition(this.fish.getX() + ahead.x, this.fish.getY() + climb, this.fish.getZ() + ahead.z, speed);
    }

    /** Above its blowhole, or above its middle once that is out of the water. */
    @Nullable
    private Vec3 surface()
    {
        Vec3 above = AirGoal.surfaceAbove(this.fish.level(), this.fish.blowhole().add(0.0, -1.0, 0.0));
        return above != null ? above : AirGoal.surfaceAbove(this.fish.level(), this.fish.position().add(0.0, 0.5, 0.0));
    }
}
