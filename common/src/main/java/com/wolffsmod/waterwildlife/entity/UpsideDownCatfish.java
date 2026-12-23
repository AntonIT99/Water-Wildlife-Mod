package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Upside-down catfish, Rückenschwimmender Kongowels, poisson-chat à l'envers. Swims belly up under logs and leaves. */
public class UpsideDownCatfish extends WildFish
{
    public UpsideDownCatfish(EntityType<? extends UpsideDownCatfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.UPSIDE_DOWN_CATFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.upside_down_catfish.";
    }
}
