package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.biology.BodyPlan;
import com.wolffsmod.waterwildlife.entity.WildFish;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.core.particles.ParticleTypes;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.sounds.SoundEvents;
import net.minecraft.world.entity.ai.goal.Goal;
import net.minecraft.world.level.Level;
import net.minecraft.world.phys.Vec3;

import java.util.EnumSet;

/**
 * Comes up for air as an arapaima or a turtle does: rises until its mouth is out of the water, gulps loudly and goes down again.
 * Under ice or a roof it tries again later. It never drowns, or a player's building could kill it unseen.
 */
public class AirGoal extends Goal
{
    private static final int SEARCH_HEIGHT = 64;
    /** As a multiple of its cruising speed. */
    private static final double HASTE = 2.0;
    private static final int LONGEST_RISE = 600;
    private static final int GULP = 14;
    private static final int LONGEST_DIVE = 60;
    private static final double DIVE_DEPTH = 1.5;
    private static final int PAUSE_AFTER_FAILURE = 200;

    private enum Phase
    {
        RISE, GULP, DIVE, DONE
    }

    private final WildFish fish;
    private Phase phase = Phase.DONE;
    private int phaseTicks;
    private int untilTry;
    /** Where its mouth will be out of the water. */
    @Nullable
    private Vec3 surface;

    public AirGoal(WildFish fish)
    {
        this.fish = fish;
        setFlags(EnumSet.of(Flag.MOVE));
    }

    @Override
    public boolean canUse()
    {
        // With a prey in its mouth it swallows first.
        if (!this.fish.needsAir() || this.untilTry-- > 0 || !this.fish.isInWater() || this.fish.isHunting())
            return false;
        this.surface = findSurface();
        if (this.surface == null)
            this.untilTry = reducedTickDelay(PAUSE_AFTER_FAILURE);
        return this.surface != null;
    }

    @Override
    public boolean canContinueToUse()
    {
        return this.phase != Phase.DONE;
    }

    @Override
    public boolean requiresUpdateEveryTick()
    {
        return true;
    }

    @Override
    public void start()
    {
        enter(Phase.RISE);
    }

    @Override
    public void stop()
    {
        this.fish.setMouthOpen(false);
        this.phase = Phase.DONE;
        ((FishMoveControl) this.fish.getMoveControl()).stop();
    }

    @Override
    public void tick()
    {
        if (this.surface == null)
            return;
        this.phaseTicks++;
        switch (this.phase)
        {
            case RISE -> rise(this.surface);
            case GULP -> {
                if (this.phaseTicks > GULP)
                {
                    this.fish.setMouthOpen(false);
                    enter(Phase.DIVE);
                }
            }
            case DIVE -> dive(this.surface);
            case DONE -> {
            }
        }
    }

    private void enter(Phase next)
    {
        this.phase = next;
        this.phaseTicks = 0;
    }

    private void rise(Vec3 goal)
    {
        if (this.fish.mouth().y >= goal.y)
        {
            gulp(goal.y);
            return;
        }
        if (this.phaseTicks > LONGEST_RISE)
        {
            this.untilTry = reducedTickDelay(PAUSE_AFTER_FAILURE);
            enter(Phase.DONE);
            return;
        }
        // It aims above the water, because it stops a little short of any goal.
        this.fish.getMoveControl().setWantedPosition(goal.x, goal.y + this.fish.lengthInBlocks(), goal.z, HASTE);
    }

    private void gulp(double height)
    {
        ((FishMoveControl) this.fish.getMoveControl()).stop();
        this.fish.breathe();
        this.fish.setMouthOpen(true);
        float size = (float) Math.min(1.0, 0.5 * this.fish.lengthInBlocks());
        // A turtle does not swallow the air but blows out the old and draws in new.
        boolean hasLungs = this.fish.biology().body() == BodyPlan.TURTLE;
        this.fish.playSound(hasLungs ? SoundEvents.PLAYER_BREATH : SoundEvents.GENERIC_DRINK, size, 0.5F);
        this.fish.playSound(SoundEvents.FISHING_BOBBER_SPLASH, 0.3F * size, 0.7F);
        Vec3 mouth = this.fish.mouth();
        if (this.fish.level() instanceof ServerLevel level)
            level.sendParticles(ParticleTypes.SPLASH, mouth.x, height + 0.1, mouth.z, 12, 0.15, 0.0, 0.15, 0.0);
        enter(Phase.GULP);
    }

    private void dive(Vec3 from)
    {
        Vec3 ahead = this.fish.position().add(this.fish.heading().multiply(1.0, 0.0, 1.0));
        if (this.phaseTicks > LONGEST_DIVE || this.fish.getY() < from.y - DIVE_DEPTH || !isWater(this.fish.blockPosition().below()))
            enter(Phase.DONE);
        else
            this.fish.getMoveControl().setWantedPosition(ahead.x, from.y - DIVE_DEPTH - this.fish.lengthInBlocks(), ahead.z, HASTE);
    }

    /** Ahead of it if possible, so that it glides up, or else straight above. */
    @Nullable
    private Vec3 findSurface()
    {
        Vec3 ahead = this.fish.position().add(this.fish.heading().multiply(1.0, 0.0, 1.0).normalize().scale(1.5 * this.fish.lengthInBlocks()));
        Vec3 above = surfaceAbove(ahead);
        return above != null ? above : surfaceAbove(this.fish.position());
    }

    @Nullable
    private Vec3 surfaceAbove(Vec3 place)
    {
        return surfaceAbove(this.fish.level(), place);
    }

    /** Where the water ends above this place, or null if there is a roof or ice, or no water at all. */
    @Nullable
    static Vec3 surfaceAbove(Level level, Vec3 place)
    {
        BlockPos.MutableBlockPos pos = BlockPos.containing(place).mutable();
        if (!OpenWater.isWater(level, pos))
            return null;
        for (int height = 0; height < SEARCH_HEIGHT; height++)
        {
            double top = pos.getY() + level.getFluidState(pos).getHeight(level, pos);
            pos.move(0, 1, 0);
            if (level.getBlockState(pos).isAir())
                return new Vec3(place.x, top, place.z);
            if (!OpenWater.isWater(level, pos))
                return null;
        }
        return null;
    }

    private boolean isWater(BlockPos pos)
    {
        return OpenWater.isWater(this.fish.level(), pos);
    }
}
