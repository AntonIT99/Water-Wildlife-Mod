package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Patagonian Blennie, Patagonien-Schleimfisch, Blennie de Patagonie. */
public class PatagonianBlennie extends WildFish
{
    public PatagonianBlennie(EntityType<? extends PatagonianBlennie> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.PATAGONIAN_BLENNIE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.patagonian_blennie.";
    }
}
