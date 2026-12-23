package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.biology.SwimStyle;
import com.wolffsmod.waterwildlife.entity.WildAnimal;
import com.wolffsmod.waterwildlife.world.Tank;
import org.jetbrains.annotations.Nullable;

import net.minecraft.world.entity.ai.goal.Goal;
import net.minecraft.world.entity.item.ItemEntity;
import net.minecraft.world.phys.Vec3;

import java.util.Comparator;
import java.util.EnumSet;

/** Comes for food that someone throws into its tank. */
public class FeedGoal extends Goal
{
    private static final int LOOK_INTERVAL = 30;
    private static final double SIGHT = 10.0;
    private static final double SMELL = 3.0;
    private static final int LONGEST_WAY = 300;
    private static final int PAUSE_AFTER_FAILURE = 200;
    private static final double HASTE = 2.5;
    private static final double SINKING = 0.04;

    private final WildAnimal fish;
    @Nullable
    private ItemEntity food;
    private int untilLook;
    private int ticksLeft;

    public FeedGoal(WildAnimal fish)
    {
        this.fish = fish;
        setFlags(EnumSet.of(Flag.MOVE));
    }

    @Override
    public boolean canUse()
    {
        Tank tank = this.fish.keeping().tank();
        if (this.untilLook-- > 0 || tank == null || !this.fish.keeping().wantsFood() || !this.fish.isInWater())
            return false;
        this.untilLook = reducedTickDelay(LOOK_INTERVAL);
        this.food = this.fish.level()
            .getEntitiesOfClass(ItemEntity.class, this.fish.getBoundingBox().inflate(SIGHT),
                item -> isThere(item) && tank.contains(item.blockPosition()) && this.fish.keeping().likes(item.getItem()) && (item.distanceTo(this.fish) < SMELL || this.fish.hasLineOfSight(item)))
            .stream().min(Comparator.comparingDouble(this.fish::distanceToSqr)).orElse(null);
        return this.food != null;
    }

    private static boolean isThere(ItemEntity item)
    {
        return item.isAlive() && item.isInWater() && !item.getItem().isEmpty();
    }

    @Override
    public boolean canContinueToUse()
    {
        return this.food != null && isThere(this.food) && this.fish.keeping().wantsFood() && this.fish.isInWater() && this.ticksLeft > 0;
    }

    @Override
    public boolean requiresUpdateEveryTick()
    {
        return true;
    }

    @Override
    public void start()
    {
        this.ticksLeft = LONGEST_WAY;
        this.fish.getNavigation().stop();
    }

    @Override
    public void stop()
    {
        if (this.ticksLeft <= 0)
            this.untilLook = reducedTickDelay(PAUSE_AFTER_FAILURE);
        this.food = null;
        this.fish.halt();
    }

    @Override
    public void tick()
    {
        if (this.food == null)
            return;
        this.ticksLeft--;
        // It floats up, out of reach of an animal that cannot leave the ground.
        if (this.fish.biology().swimStyle() == SwimStyle.WALKING)
            this.food.setDeltaMovement(this.food.getDeltaMovement().multiply(1.0, 0.0, 1.0).add(0.0, -SINKING, 0.0));
        Vec3 bite = this.food.getBoundingBox().getCenter();
        if (this.fish.mouth().distanceTo(bite) < 0.2 + 0.2 * this.fish.lengthInBlocks())
        {
            this.fish.eat(this.food);
            return;
        }
        if (this.fish.horizontalCollision && bite.distanceTo(this.fish.position()) > 1.0 + this.fish.lengthInBlocks())
            this.fish.goTo(bite, HASTE);
        if (!this.fish.getNavigation().isDone())
            return;
        // Beyond the food, because a fish has arrived when its middle is near, not its mouth.
        Vec3 beyond = bite.add(bite.subtract(this.fish.position()).normalize().scale(0.5 * this.fish.lengthInBlocks()));
        this.fish.getMoveControl().setWantedPosition(beyond.x, bite.y - this.fish.biology().mouthHeight() * this.fish.lengthInBlocks(), beyond.z, Math.min(HASTE, this.fish.burst()));
    }
}
