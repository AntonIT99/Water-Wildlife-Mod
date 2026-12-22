package com.wolffsmod.waterwildlife.platform;

import software.bernie.geckolib.animatable.GeoEntity;
import software.bernie.geckolib.core.animatable.instance.AnimatableInstanceCache;
import software.bernie.geckolib.core.animation.AnimatableManager;
import software.bernie.geckolib.core.animation.AnimationController;
import software.bernie.geckolib.core.animation.RawAnimation;
import software.bernie.geckolib.util.GeckoLibUtil;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.animal.WaterAnimal;
import net.minecraft.world.level.Level;

/**
 * GeckoLib's side of a creature. It is platform code because GeckoLib keeps its animation classes in
 * different packages on the two versions; behaviour belongs in the shared subclasses.
 */
public abstract class AnimatedWaterAnimal extends WaterAnimal implements GeoEntity
{
    /** How long one animation takes to blend into the next, in ticks. */
    private static final int BLEND_TICKS = 5;

    private final AnimatableInstanceCache cache = GeckoLibUtil.createInstanceCache(this);

    protected AnimatedWaterAnimal(EntityType<? extends AnimatedWaterAnimal> type, Level level)
    {
        super(type, level);
    }

    /** The animation that plays whenever nothing else does. */
    protected abstract String loopingAnimation();

    @Override
    public void registerControllers(AnimatableManager.ControllerRegistrar controllers)
    {
        RawAnimation loop = RawAnimation.begin().thenLoop(loopingAnimation());
        controllers.add(new AnimationController<>(this, "movement", BLEND_TICKS, state -> state.setAndContinue(loop)));
    }

    @Override
    public AnimatableInstanceCache getAnimatableInstanceCache()
    {
        return cache;
    }
}
