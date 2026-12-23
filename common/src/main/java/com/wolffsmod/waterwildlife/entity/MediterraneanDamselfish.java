package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Mediterranean damselfish, Mönchsfisch, castagnole. Dark clouds of them hang in open water above the rocks. */
public class MediterraneanDamselfish extends WildFish
{
    public MediterraneanDamselfish(EntityType<? extends MediterraneanDamselfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.MEDITERRANEAN_DAMSELFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.mediterranean_damselfish.";
    }
}
