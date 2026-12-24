package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Pineconefish, Japanischer Tannenzapfenfisch, poisson-ananas japonais. Carries glowing bacteria on its lower jaw. */
public class Pineconefish extends WildFish
{
    public Pineconefish(EntityType<? extends Pineconefish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.PINECONEFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.pineconefish.";
    }
}
