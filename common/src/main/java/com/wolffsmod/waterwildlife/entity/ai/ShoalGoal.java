package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.entity.WildFish;
import com.wolffsmod.waterwildlife.world.Tank;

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
    /** Where nothing threatens them, they keep farther apart. */
    private static final double LOOSE = 1.7;
    private static final double HASTE_IN_TANK = 1.6;
    /** In a tank, in body lengths. */
    private static final double LEFT_BEHIND = 15.0;
    /** Of very long animals, for which the distances in blocks above are too small. In body lengths. */
    private static final double SEARCH_RADIUS_OF_HUGE = 3.0;
    private static final double LOST_DISTANCE_OF_HUGE = 5.0;
    /** The sea is flat for them: one at the usual height above the other would be in the air or in the ground. */
    private static final double HUGE_ABOVE_EACH_OTHER = 0.1;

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
        this.fish.followHeir();
        if (canContinueToUse())
            return true;
        if (this.untilSearch-- > 0)
            return false;
        this.untilSearch = reducedTickDelay(SEARCH_INTERVAL / 2 + this.fish.getRandom().nextInt(SEARCH_INTERVAL));
        for (WildFish other : this.fish.level().getEntitiesOfClass(this.fish.getClass(),
            this.fish.getBoundingBox().inflate(this.fish.biology().isHuge() ? SEARCH_RADIUS_OF_HUGE * this.fish.lengthInBlocks() : SEARCH_RADIUS),
            candidate -> candidate.canLead(this.fish) && isWithUs(candidate)))
        {
            this.fish.follow(other);
            return true;
        }
        return false;
    }

    /** A shoal in the next tank looks near, but the glass is in between. */
    private boolean isWithUs(WildFish other)
    {
        Tank tank = this.fish.tank();
        return tank == null || tank.contains(other.blockPosition());
    }

    @Override
    public boolean canContinueToUse()
    {
        WildFish leader = this.fish.leader();
        return leader != null && leader.isAlive() && !leader.isCaught() && this.fish.isInWater() && this.fish.distanceToSqr(leader) < Mth.square(lostDistance()) && isWithUs(leader);
    }

    private double lostDistance()
    {
        return this.fish.biology().isHuge() ? LOST_DISTANCE_OF_HUGE * this.fish.lengthInBlocks() : LOST_DISTANCE;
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
        Tank tank = this.fish.tank();
        if (tank != null)
            // Beside the leader too the glass is in the way, and there everyone would crowd at the leader itself.
            target = tank.fit(this.fish, leader.position(), leader.position().add(this.place.scale(Math.min(LOOSE * radius, 0.5 * Math.cbrt(tank.volume())))));
        else if (!this.fish.level().getFluidState(BlockPos.containing(target)).is(FluidTags.WATER))
            target = leader.position();

        double distance = target.distanceTo(this.fish.position());
        if (this.fish.horizontalCollision && distance > 1.0 && !this.fish.biology().isHuge())
        {
            this.fish.getNavigation().moveTo(leader, 1.5);
            return;
        }
        double lengthsAway = distance / this.fish.lengthInBlocks();
        if (tank != null)
        {
            // In no hurry as long as the others are near.
            double fastest = lengthsAway < LEFT_BEHIND ? HASTE_IN_TANK : this.fish.burst() * 0.6;
            if (lengthsAway > 1.0)
                this.fish.getMoveControl().setWantedPosition(target.x, target.y, target.z, Mth.clamp(0.4 + 0.15 * lengthsAway, 0.6, fastest));
            return;
        }
        if (lengthsAway > 0.6)
            this.fish.getMoveControl().setWantedPosition(target.x, target.y, target.z, Mth.clamp(0.5 + 0.35 * lengthsAway, 0.5, this.fish.burst() * 0.6));
    }

    /** Anywhere in a flattened ball, but not on top of the leader. */
    private Vec3 choosePlace()
    {
        var random = this.fish.getRandom();
        Vec3 direction = new Vec3(random.nextGaussian(), random.nextGaussian() * (this.fish.biology().isHuge() ? HUGE_ABOVE_EACH_OTHER : 0.5), random.nextGaussian()).normalize();
        return direction.scale(0.6 + 0.6 * random.nextDouble());
    }
}
