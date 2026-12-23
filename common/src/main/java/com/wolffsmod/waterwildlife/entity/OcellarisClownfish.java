package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Ocellaris clownfish, Falscher Clownfisch, poisson-clown à trois bandes. Never far from its home. */
public class OcellarisClownfish extends WildFish
{
    public OcellarisClownfish(EntityType<? extends OcellarisClownfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.OCELLARIS_CLOWNFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.ocellaris_clownfish.";
    }
}
