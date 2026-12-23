package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Razorback sucker, Buckelsauger, meunier bossu. A keel behind its head holds it to the bottom in floods. */
public class RazorbackSucker extends WildFish
{
    public RazorbackSucker(EntityType<? extends RazorbackSucker> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.RAZORBACK_SUCKER;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.razorback_sucker.";
    }
}
