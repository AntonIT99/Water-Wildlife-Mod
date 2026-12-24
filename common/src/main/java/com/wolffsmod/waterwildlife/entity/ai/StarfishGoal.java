package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.entity.WildAnimal;
import com.wolffsmod.waterwildlife.entity.WildFish;
import com.wolffsmod.waterwildlife.platform.WildlifeConfig;

import net.minecraft.SharedConstants;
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
    /** In ticks. A snail gets longer, as a multiple of what a straight way takes it. */
    private static final int LONGEST_WAY = 4800;
    private static final double DETOURS = 2.0;
    private static final int PAUSE_AFTER_FAILURE = 1200;
    private static final int AIM_INTERVAL = 10;
    /** So near it goes straight there, for paths lead only from block to block. */
    private static final double LAST_STRETCH = 1.5;
    /** A minute in place of days, and days in place of hours until the next one: both chosen for the game. */
    private static final int MEAL = 1200;
    private static final int SATED = 72000;
    /** A little more than a third of its health, so that it dies of the third meal at the latest, however large it is. */
    private static final double LEAST_HARM = 0.34;
    /** So close another of its kind shares the meal: they live in pairs. */
    private static final double COMPANY = 2.0;
    private static final double TOUCH = 0.02;
    private static final float TURN = 10.0F;

    private final WildAnimal animal;
    /** Only for one that swims: a walker has weight. */
    @Nullable
    private final Landing landing;
    private int untilLook;
    @Nullable
    private WildAnimal starfish;
    private int wayLeft;
    private int mealLeft;
    private int untilAim;

    public StarfishGoal(WildAnimal animal)
    {
        this.animal = animal;
        this.landing = animal instanceof WildFish fish ? new Landing(fish) : null;
        setFlags(EnumSet.of(Flag.MOVE));
    }

    @Override
    public boolean canUse()
    {
        if (this.untilLook-- > 0 || !this.animal.isHungry() || !isFree() || !WildlifeConfig.animalsEatStarfish())
            return false;
        this.untilLook = reducedTickDelay(LOOK_INTERVAL);
        this.starfish = this.animal.level().getEntitiesOfClass(WildAnimal.class, this.animal.getBoundingBox().inflate(SIGHT, STEEPEST_WAY, SIGHT), this::suits).stream()
            .min(Comparator.comparingDouble(this.animal::distanceToSqr)).filter(this.animal::hasLineOfSight).orElse(null);
        return this.starfish != null;
    }

    private boolean isFree()
    {
        return this.animal.isInWater() && this.animal.threat() == null;
    }

    private boolean suits(WildAnimal other)
    {
        return other.isAlive() && other.isInWater() && this.animal.species().feedsOnStarfish(other.species()) && (other.isWild() || WildlifeConfig.huntersEatKeptFish())
            && (this.animal.tank() == null || this.animal.tank().contains(other.blockPosition()));
    }

    @Override
    public boolean canContinueToUse()
    {
        return this.starfish != null && this.starfish.isAlive() && this.starfish.isInWater() && isFree() && this.animal.isHungry() && this.wayLeft > 0 && this.mealLeft > 0;
    }

    @Override
    public boolean requiresUpdateEveryTick()
    {
        return true;
    }

    @Override
    public void start()
    {
        this.animal.halt();
        leaveGround();
        double seconds = DETOURS * SIGHT / (HASTE * this.animal.biology().cruiseSpeed() * this.animal.lengthInBlocks());
        this.wayLeft = Math.max(LONGEST_WAY, (int) (seconds * SharedConstants.TICKS_PER_SECOND));
        this.mealLeft = MEAL;
        this.untilAim = 0;
    }

    @Override
    public void stop()
    {
        // Half a meal is none, so that a player who disturbs it saves the starfish.
        if (this.starfish != null && this.starfish.isAlive() && this.mealLeft <= 0)
        {
            for (WildAnimal guest : this.animal.level().getEntitiesOfClass(WildAnimal.class, this.animal.getBoundingBox().inflate(COMPANY), other -> other.getType() == this.animal.getType()))
                guest.fill(SATED);
            // One no longer than the eater is eaten up.
            double harm = Mth.clamp(this.animal.length() / this.starfish.length(), LEAST_HARM, 1.0);
            float left = this.starfish.getHealth() - (float) harm * this.starfish.getMaxHealth();
            if (left > 0.0F)
                this.starfish.setHealth(left);
            else
                this.starfish.discard();
        }
        else
            this.untilLook = reducedTickDelay(PAUSE_AFTER_FAILURE);
        this.starfish = null;
        this.animal.halt();
    }

    @Override
    public void tick()
    {
        WildAnimal food = this.starfish;
        if (food == null)
            return;
        double reach = 0.5 * this.animal.lengthInBlocks() + TOUCH;
        if (this.animal.getBoundingBox().inflate(reach, TOUCH, reach).intersects(food.getBoundingBox()))
        {
            // Real ones turn it on its back, so that it cannot creep away.
            food.halt();
            if (this.landing == null)
                this.animal.halt();
            else if (!this.animal.getNavigation().isDone())
                this.animal.getNavigation().stop();
            Vec3 way = food.position().subtract(this.animal.position());
            this.animal.setYRot(Mth.approachDegrees(this.animal.getYRot(), (float) (Mth.atan2(way.z, way.x) * Mth.RAD_TO_DEG) - 90.0F, TURN));
            if (this.landing == null || this.landing.settle())
                this.mealLeft--;
            this.untilAim = 0;
            return;
        }
        this.wayLeft--;
        if (this.untilAim-- > 0)
            return;
        this.untilAim = AIM_INTERVAL;
        leaveGround();
        if (this.landing == null)
        {
            // It finds no paths but climbs over what is in its way, and stops as soon as it touches it.
            this.animal.goTo(food.position(), HASTE);
            return;
        }
        Vec3 place = besides(food);
        if (this.animal.position().distanceTo(place) < LAST_STRETCH)
        {
            this.animal.getNavigation().stop();
            this.animal.getMoveControl().setWantedPosition(place.x, place.y, place.z, HASTE);
        }
        else if (this.animal.getNavigation().isDone())
            this.animal.getNavigation().moveTo(place.x, place.y, place.z, HASTE);
    }

    private void leaveGround()
    {
        if (this.landing != null)
            this.landing.leave();
    }

    /** At the middle of the nearest side of its box, where an arm ends. Within the box the two would push each other away. */
    private Vec3 besides(WildAnimal food)
    {
        double half = 0.5 * food.getBbWidth();
        double out = half + 0.5 * this.animal.lengthInBlocks();
        double x = this.animal.getX() - food.getX();
        double z = this.animal.getZ() - food.getZ();
        double along = 0.3 * half;
        Vec3 way = Math.abs(x) > Math.abs(z) ? new Vec3(Math.copySign(out, x), 0.0, Mth.clamp(z, -along, along)) : new Vec3(Mth.clamp(x, -along, along), 0.0, Math.copySign(out, z));
        return food.position().add(way);
    }
}
