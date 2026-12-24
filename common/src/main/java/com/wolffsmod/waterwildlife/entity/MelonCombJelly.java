package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Melon comb jelly, Melonenqualle, béroé. All mouth, and swallows other comb jellies whole. */
public class MelonCombJelly extends WildJellyfish
{
    public MelonCombJelly(EntityType<? extends MelonCombJelly> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.MELON_COMB_JELLY;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.melon_comb_jelly.";
    }
}
