package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Firemouth Cichlid, Feuermaulbuntbarsch, Cichlidé à gorge de feu. */
public class FiremouthCichlid extends WildFish
{
    public FiremouthCichlid(EntityType<? extends FiremouthCichlid> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.FIREMOUTH_CICHLID;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.firemouth_cichlid.";
    }
}
