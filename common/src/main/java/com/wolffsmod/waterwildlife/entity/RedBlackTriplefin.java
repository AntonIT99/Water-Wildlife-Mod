package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Red-black triplefin, Roter Spitzkopfschleimfisch, triptérygion rouge. Tiny, with three dorsal fins; the male is red with a black head. */
public class RedBlackTriplefin extends WildFish
{
    public RedBlackTriplefin(EntityType<? extends RedBlackTriplefin> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.RED_BLACK_TRIPLEFIN;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.red_black_triplefin.";
    }
}
