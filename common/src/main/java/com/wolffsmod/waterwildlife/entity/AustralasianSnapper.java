package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Australasian snapper, Australischer Schnapper, vivaneau d'Australie. Pink with bright blue dots. */
public class AustralasianSnapper extends WildFish
{
    public AustralasianSnapper(EntityType<? extends AustralasianSnapper> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.AUSTRALASIAN_SNAPPER;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.australasian_snapper.";
    }
}
