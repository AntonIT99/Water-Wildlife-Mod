package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Sphinx blenny, Sphinx-Schleimfisch, blennie sphinx. A tiny blenny of sunlit rocks just below the surface. */
public class SphinxBlenny extends WildFish
{
    public SphinxBlenny(EntityType<? extends SphinxBlenny> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SPHINX_BLENNY;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.sphinx_blenny.";
    }
}
