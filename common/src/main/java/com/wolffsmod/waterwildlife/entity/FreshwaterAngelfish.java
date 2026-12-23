package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Freshwater angelfish, Skalar, scalaire. A thin disc with tall fins, made for swimming between stems. */
public class FreshwaterAngelfish extends WildFish
{
    public FreshwaterAngelfish(EntityType<? extends FreshwaterAngelfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.FRESHWATER_ANGELFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.freshwater_angelfish.";
    }
}
