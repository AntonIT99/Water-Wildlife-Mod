package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Cuckoo wrasse, Kuckuckslippfisch, vieille coquette. The large ones are males in blue and orange. */
public class CuckooWrasse extends WildFish
{
    public CuckooWrasse(EntityType<? extends CuckooWrasse> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.CUCKOO_WRASSE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.cuckoo_wrasse.";
    }
}
