package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Greater weever, Großes Petermännchen, grande vive. Lies in the sand with venomous spines on its back and gill covers. */
public class GreaterWeever extends WildFish
{
    public GreaterWeever(EntityType<? extends GreaterWeever> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GREATER_WEEVER;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.greater_weever.";
    }
}
