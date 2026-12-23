package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.entity.WildFish;

import net.minecraft.core.BlockPos;
import net.minecraft.tags.FluidTags;
import net.minecraft.util.Mth;
import net.minecraft.world.entity.ai.goal.Goal;
import net.minecraft.world.phys.Vec3;

import java.util.EnumSet;

/**
 * Keeps a fish at its own place in a shoal.
 *
 * <p>
 * Only the leader finds paths. The others steer straight for a place beside it, which costs next to
 * nothing per fish, and fall back to a path only when something is in the way.
 */
public class ShoalGoal extends Goal
{
    private static final int SEARCH_INTERVAL = 200;
    private static final double SEARCH_RADIUS = 8.0;
    private static final double LOST_DISTANCE = 16.0;
    /** Distance between neighbours, in body lengths. */
    private static final double SPACING = 1.6;

    private final WildFish fish;
    private int untilSearch;
    /** This fish's place, as a direction from the middle of the shoal and a share of its radius. */
    private Vec3 place = Vec3.ZERO;
    private int untilNewPlace;

    public ShoalGoal(WildFish fish)
    {
        this.fish = fish;
        setFlags(EnumSet.of(Flag.MOVE));
    }

    @Override
    public boolean canUse()
    {
        if (this.fish.isSolitary() || this.fish.hasFollowers() || !this.fish.isInWater())
            return false;
        if (canContinueToUse())
            return true;
        this.fish.leaveShoal();
        if (this.untilSearch-- > 0)
            return false;
        this.untilSearch = reducedTickDelay(SEARCH_INTERVAL / 2 + this.fish.getRandom().nextInt(SEARCH_INTERVAL));
        for (WildFish other : this.fish.level().getEntitiesOfClass(this.fish.getClass(), this.fish.getBoundingBox().inflate(SEARCH_RADIUS), candidate -> candidate.canLead(this.fish)))
        {
            this.fish.follow(other);
            return true;
        }
        return false;
    }

    @Override
    public boolean canContinueToUse()
    {
        WildFish leader = this.fish.leader();
        return leader != null && leader.isAlive() && !leader.isCaught() && this.fish.isInWater() && this.fish.distanceToSqr(leader) < LOST_DISTANCE * LOST_DISTANCE;
    }

    @Override
    public void start()
    {
        this.untilNewPlace = 0;
    }

    @Override
    public void stop()
    {
        this.fish.getNavigation().stop();
        ((FishMoveControl) this.fish.getMoveControl()).stop();
    }

    @Override
    public void tick()
    {
        WildFish leader = this.fish.leader();
        if (leader == null)
            return;
        if (this.untilNewPlace-- <= 0)
        {
            this.untilNewPlace = adjustedTickDelay(100 + this.fish.getRandom().nextInt(200));
            this.place = choosePlace();
        }
        if (!this.fish.getNavigation().isDone())
            return;

        double radius = SPACING * this.fish.lengthInBlocks() * Math.cbrt(leader.shoalSize());
        // Aim ahead of a moving leader, or the shoal would trail behind it like a tail.
        Vec3 target = leader.position().add(leader.getDeltaMovement().scale(20.0)).add(this.place.scale(radius));
        if (!this.fish.level().getFluidState(BlockPos.containing(target)).is(FluidTags.WATER))
            target = leader.position();

        double distance = target.distanceTo(this.fish.position());
        if (this.fish.horizontalCollision && distance > 1.0)
        {
            this.fish.getNavigation().moveTo(leader, 1.5);
            return;
        }
        double lengthsAway = distance / this.fish.lengthInBlocks();
        if (lengthsAway > 0.6)
            this.fish.getMoveControl().setWantedPosition(target.x, target.y, target.z, Mth.clamp(0.5 + 0.35 * lengthsAway, 0.5, this.fish.burst() * 0.6));
    }

    /** Anywhere in a flattened ball, but not on top of the leader. */
    private Vec3 choosePlace()
    {
        var random = this.fish.getRandom();
        Vec3 direction = new Vec3(random.nextGaussian(), random.nextGaussian() * 0.5, random.nextGaussian()).normalize();
        return direction.scale(0.6 + 0.6 * random.nextDouble());
    }
}
