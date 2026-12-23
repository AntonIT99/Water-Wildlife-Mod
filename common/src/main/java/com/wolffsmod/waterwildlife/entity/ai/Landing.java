package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.entity.WildFish;

import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.Vec3;

/**
 * Lets an animal come to lie right on the ground. Animals have no weight here, and no way that they swim ends
 * exactly on it, so they sink the last bit.
 */
final class Landing
{
    /** How often it feels for the ground, which someone may have dug away. Goals run every other tick. */
    private static final int FEEL_INTERVAL = 10;
    /** In blocks per tick. */
    private static final double SINKING = 0.03;
    private static final double GROUND = 0.03;

    private final WildFish fish;
    private int untilFeel;
    private boolean lying;

    Landing(WildFish fish)
    {
        this.fish = fish;
    }

    /** To be called whenever it sets off. */
    void leave()
    {
        this.lying = false;
        this.untilFeel = 0;
    }

    /** To be called as long as it is to lie, and returns whether it does. */
    boolean settle()
    {
        if (!this.lying || this.untilFeel-- <= 0)
        {
            this.untilFeel = FEEL_INTERVAL;
            this.lying = isOnGround();
        }
        if (this.lying)
            return true;
        // Without a halt, the last point of its way, which can be out of reach, would pull it up again.
        ((FishMoveControl) this.fish.getMoveControl()).stop();
        this.fish.setDeltaMovement(this.fish.getDeltaMovement().x, -SINKING, this.fish.getDeltaMovement().z);
        return false;
    }

    /** Vanilla's own answer is only right in a tick in which the fish moved down. */
    boolean isOnGround()
    {
        double half = 0.49 * this.fish.getBbWidth();
        Vec3 at = this.fish.position();
        return !this.fish.level().noCollision(this.fish, new AABB(at.x - half, at.y - GROUND, at.z - half, at.x + half, at.y, at.z + half));
    }
}
