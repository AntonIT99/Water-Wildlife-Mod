package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Neon tetra, Neonsalmler, néon bleu. Tiny, and always in a shoal. */
public class NeonTetra extends WildFish
{
    public NeonTetra(EntityType<? extends NeonTetra> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.NEON_TETRA;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.neon_tetra.";
    }
}
