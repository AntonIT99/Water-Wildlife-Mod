package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.entity.WildFish;
import org.jetbrains.annotations.Nullable;

import net.minecraft.world.entity.ai.goal.Goal;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.Vec3;

import java.util.EnumSet;

/** Lies on the bottom day and night, and every few minutes swims a short way to another place there. */
public class RestGoal extends Goal
{
    private static final int SHORTEST_REST = 2400;
    private static final int LONGEST_REST = 7200;
    /** Hunger makes it restless: it tries another place after a quarter of the time. */
    private static final int HUNGRY_HASTE = 4;
    /** How often it feels for the ground, which someone may have dug away. */
    private static final int FEEL_INTERVAL = 20;
    private static final int PLACES_TO_TRY = 5;
    private static final int LOOK_FROM_ABOVE = 2;
    /** As a multiple of its cruising speed. In open water it has no cover, so it does not linger there. */
    private static final double HASTE = 2.5;
    /** In blocks per tick. */
    private static final double SINKING = 0.03;
    private static final double GROUND = 0.03;

    private final WildFish fish;
    private int untilMove;
    private int untilFeel;
    private boolean lying;

    public RestGoal(WildFish fish)
    {
        this.fish = fish;
        this.untilMove = restingTime();
        setFlags(EnumSet.of(Flag.MOVE));
    }

    @Override
    public boolean canUse()
    {
        return this.fish.isInWater();
    }

    /** After it appeared, fled or hunted, it goes down first. */
    @Override
    public void start()
    {
        this.lying = false;
        this.untilFeel = 0;
        if (!isOnGround())
            swimToNewPlace();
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
        if (!this.fish.getNavigation().isDone())
            return;
        this.untilMove -= this.fish.isHungry() ? HUNGRY_HASTE : 1;
        if (this.untilMove <= 0)
        {
            this.untilMove = restingTime();
            this.lying = false;
            swimToNewPlace();
            return;
        }
        if (!this.lying || this.untilFeel-- <= 0)
        {
            this.untilFeel = adjustedTickDelay(FEEL_INTERVAL);
            this.lying = isOnGround();
        }
        if (this.lying)
            return;
        // Fish have no weight here, and the one way that ends right on the ground is to sink the last bit. Without a
        // halt, the last point of its way, which can be out of reach, would pull it up again.
        ((FishMoveControl) this.fish.getMoveControl()).stop();
        this.fish.setDeltaMovement(this.fish.getDeltaMovement().x, -SINKING, this.fish.getDeltaMovement().z);
    }

    private int restingTime()
    {
        return adjustedTickDelay(this.fish.getRandom().nextIntBetweenInclusive(SHORTEST_REST, LONGEST_REST));
    }

    private void swimToNewPlace()
    {
        Vec3 place = findPlace();
        if (place != null)
            this.fish.getNavigation().moveTo(place.x, place.y, place.z, HASTE);
    }

    @Nullable
    private Vec3 findPlace()
    {
        for (int i = 0; i < PLACES_TO_TRY; i++)
        {
            Vec3 place = Seabed.near(this.fish, i % 2 == 0 ? LOOK_FROM_ABOVE : 0);
            if (place != null)
                return place;
        }
        return null;
    }

    /** Vanilla's own answer is only right in a tick in which the fish moved down. */
    private boolean isOnGround()
    {
        double half = 0.49 * this.fish.getBbWidth();
        Vec3 at = this.fish.position();
        return !this.fish.level().noCollision(this.fish, new AABB(at.x - half, at.y - GROUND, at.z - half, at.x + half, at.y, at.z + half));
    }
}
