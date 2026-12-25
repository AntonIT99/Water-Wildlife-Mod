package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Hilsa shad, Hilsa, alose hilsa. Leaves the Bay of Bengal in great shoals to spawn in the rivers. */
public class HilsaShad extends WildFish
{
    public HilsaShad(EntityType<? extends HilsaShad> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.HILSA_SHAD;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.hilsa_shad.";
    }
}
