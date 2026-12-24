package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.entity.WildAnimal;
import com.wolffsmod.waterwildlife.entity.WildFish;
import com.wolffsmod.waterwildlife.platform.WildlifeConfig;

import net.minecraft.util.Mth;
import net.minecraft.world.entity.ai.goal.Goal;
import net.minecraft.world.phys.Vec3;

import javax.annotation.Nullable;
import java.util.Comparator;
import java.util.EnumSet;

/**
 * Walks up to a starfish and feeds on it, as the harlequin shrimp does. It is far too small to swallow one, so this is no hunt: the starfish
 * loses a little at each meal and dies only of several. Meals are rare, for each animal here stands for many.
 */
public class StarfishGoal extends Goal
{
    private static final int LOOK_INTERVAL = 100;
    private static final double SIGHT = 6.0;
    /** It cannot climb further. */
    private static final double STEEPEST_WAY = 2.0;
    /** As fast as it walks without darting. */
    private static final double HASTE = 2.5;
    private static final int LONGEST_WAY = 4800;
    private static final int PAUSE_AFTER_FAILURE = 1200;
    private static final int AIM_INTERVAL = 10;
    /** So near it goes straight there, for paths lead only from block to block. */
    private static final double LAST_STRETCH = 1.5;
    /** A minute in place of days, and days in place of hours until the next one: both chosen for the game. */
    private static final int MEAL = 1200;
    private static final int SATED = 72000;
    /** A little more than a third of its health, so that it dies of the third meal, however large it is. */
    private static final float HARM = 0.34F;
    /** So close another of its kind shares the meal: they live in pairs. */
    private static final double COMPANY = 2.0;
    private static final double TOUCH = 0.02;
    private static final float TURN = 10.0F;

    private final WildFish fish;
    private final Landing landing;
    private int untilLook;
    @Nullable
    private WildAnimal starfish;
    private int wayLeft;
    private int mealLeft;
    private int untilAim;

    public StarfishGoal(WildFish fish)
    {
        this.fish = fish;
        this.landing = new Landing(fish);
        setFlags(EnumSet.of(Flag.MOVE));
    }

    @Override
    public boolean canUse()
    {
        if (this.untilLook-- > 0 || !this.fish.isHungry() || !isFree() || !WildlifeConfig.shrimpsEatStarfish())
            return false;
        this.untilLook = reducedTickDelay(LOOK_INTERVAL);
        this.starfish = this.fish.level().getEntitiesOfClass(WildAnimal.class, this.fish.getBoundingBox().inflate(SIGHT, STEEPEST_WAY, SIGHT), this::suits).stream()
            .min(Comparator.comparingDouble(this.fish::distanceToSqr)).filter(this.fish::hasLineOfSight).orElse(null);
        return this.starfish != null;
    }

    private boolean isFree()
    {
        return this.fish.isInWater() && this.fish.threat() == null;
    }

    private boolean suits(WildAnimal other)
    {
        return other.isAlive() && other.isInWater() && this.fish.species().feedsOnStarfish(other.species()) && (other.isWild() || WildlifeConfig.huntersEatKeptFish())
            && (this.fish.tank() == null || this.fish.tank().contains(other.blockPosition()));
    }

    @Override
    public boolean canContinueToUse()
    {
        return this.starfish != null && this.starfish.isAlive() && this.starfish.isInWater() && isFree() && this.fish.isHungry() && this.wayLeft > 0 && this.mealLeft > 0;
    }

    @Override
    public boolean requiresUpdateEveryTick()
    {
        return true;
    }

    @Override
    public void start()
    {
        this.fish.halt();
        this.landing.leave();
        this.wayLeft = LONGEST_WAY;
        this.mealLeft = MEAL;
        this.untilAim = 0;
    }

    @Override
    public void stop()
    {
        // Half a meal is none, so that a player who disturbs it saves the starfish.
        if (this.starfish != null && this.starfish.isAlive() && this.mealLeft <= 0)
        {
            for (WildFish guest : this.fish.level().getEntitiesOfClass(WildFish.class, this.fish.getBoundingBox().inflate(COMPANY), other -> other.getType() == this.fish.getType()))
                guest.fill(SATED);
            float left = this.starfish.getHealth() - HARM * this.starfish.getMaxHealth();
            if (left > 0.0F)
                this.starfish.setHealth(left);
            else
                this.starfish.discard();
        }
        else
            this.untilLook = reducedTickDelay(PAUSE_AFTER_FAILURE);
        this.starfish = null;
        this.fish.halt();
    }

    @Override
    public void tick()
    {
        WildAnimal food = this.starfish;
        if (food == null)
            return;
        double reach = 0.5 * this.fish.lengthInBlocks() + TOUCH;
        if (this.fish.getBoundingBox().inflate(reach, TOUCH, reach).intersects(food.getBoundingBox()))
        {
            // Real ones turn it on its back, so that it cannot creep away.
            food.halt();
            if (!this.fish.getNavigation().isDone())
                this.fish.getNavigation().stop();
            Vec3 way = food.position().subtract(this.fish.position());
            this.fish.setYRot(Mth.approachDegrees(this.fish.getYRot(), (float) (Mth.atan2(way.z, way.x) * Mth.RAD_TO_DEG) - 90.0F, TURN));
            if (this.landing.settle())
                this.mealLeft--;
            this.untilAim = 0;
            return;
        }
        this.wayLeft--;
        if (this.untilAim-- > 0)
            return;
        this.untilAim = AIM_INTERVAL;
        this.landing.leave();
        Vec3 place = besides(food);
        if (this.fish.position().distanceTo(place) < LAST_STRETCH)
        {
            this.fish.getNavigation().stop();
            this.fish.getMoveControl().setWantedPosition(place.x, place.y, place.z, HASTE);
        }
        else if (this.fish.getNavigation().isDone())
            this.fish.getNavigation().moveTo(place.x, place.y, place.z, HASTE);
    }

    /** At the middle of the nearest side of its box, where an arm ends. Within the box the two would push each other away. */
    private Vec3 besides(WildAnimal food)
    {
        double half = 0.5 * food.getBbWidth();
        double out = half + 0.5 * this.fish.lengthInBlocks();
        double x = this.fish.getX() - food.getX();
        double z = this.fish.getZ() - food.getZ();
        double along = 0.3 * half;
        Vec3 way = Math.abs(x) > Math.abs(z) ? new Vec3(Math.copySign(out, x), 0.0, Mth.clamp(z, -along, along)) : new Vec3(Mth.clamp(x, -along, along), 0.0, Math.copySign(out, z));
        return food.position().add(way);
    }
}
