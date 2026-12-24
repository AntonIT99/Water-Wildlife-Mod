package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Irukandji jellyfish, Irukandji-Qualle, méduse Irukandji. As small as a thumbnail. */
public class IrukandjiJellyfish extends WildJellyfish
{
    public IrukandjiJellyfish(EntityType<? extends IrukandjiJellyfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.IRUKANDJI_JELLYFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.irukandji_jellyfish.";
    }
}
